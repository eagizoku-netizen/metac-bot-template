import argparse
import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# 2026-12-24 blind rescore v4 (avg 0.794; items 1 and 4 at 0/3):
# the per-forecaster opening block never reaches the top of the
# aggregated comment, whose SUMMARY carries only the final figure.
# Copy the first Conclusion / Decisive factor / Reversal condition
# block found in the explanation to the very top, mechanically and
# verbatim. This is a fixed formatting step applied to every
# question: no prediction value is read or changed, nothing is
# invented when no block is found, and it is idempotent.
_OPENING_BLOCK_RE = re.compile(
    r"(?:\*\*)?Conclusion:(?:\*\*)?[ \t]*(?P<conclusion>.+?)[ \t]*"
    r"(?:\*\*)?Decisive factor:(?:\*\*)?[ \t]*(?P<decisive>.+?)[ \t]*"
    r"(?:\*\*)?Reversal condition:(?:\*\*)?[ \t]*(?P<reversal>[^\n]+)",
    re.DOTALL,
)
_OPENING_HEADING = "**Opening**"  # not a markdown heading: a new "#" section shifts framework section indexes (summary must stay index 0) and crashed log_report_summary after publish on 2026-12-25 (Actions run 51632119346)


def _fmt_num(value: float) -> str:
    """Round to ~4 significant figures; no spurious precision."""
    return f"{value:.4g}"


def _interp_percentile(points: list, target: float):
    """Linear interpolation of value at target percentile (0-1)."""
    pts = sorted(points)
    if not pts:
        return None
    if target <= pts[0][0]:
        return pts[0][1]
    if target >= pts[-1][0]:
        return pts[-1][1]
    for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
        if p0 <= target <= p1:
            if p1 == p0:
                return v0
            return v0 + (v1 - v0) * (target - p0) / (p1 - p0)
    return pts[-1][1]


def format_final_value(report) -> str | None:
    """Aggregated final value as a short label, or None if unknown.

    2026-12-25 blind rescore v5 item 1 was 0/3 because the opening
    Conclusion carried the first forecaster's individual value, not
    the aggregated final. This reads report.prediction (already
    aggregated) and formats it mechanically; the prediction itself
    is never changed.
    """
    pred = getattr(report, "prediction", None)
    if isinstance(pred, bool):
        return None
    if isinstance(pred, (int, float)):
        return f"{pred:.1%} Yes (aggregated final)"
    options = getattr(pred, "predicted_options", None)
    if options:
        try:
            best = max(options, key=lambda o: o.probability)
            return (
                f"{best.option_name} {best.probability:.1%} "
                "(aggregated final, most likely)"
            )
        except Exception:
            return None
    declared = getattr(pred, "declared_percentiles", None)
    if declared:
        try:
            points = [(float(d.percentile), float(d.value)) for d in declared]
            median = _interp_percentile(points, 0.5)
            q1 = _interp_percentile(points, 0.25)
            q3 = _interp_percentile(points, 0.75)
            if median is None:
                return None
            return (
                f"median ~{_fmt_num(median)} "
                f"(IQR {_fmt_num(q1)}-{_fmt_num(q3)}, aggregated final)"
            )
        except Exception:
            return None
    return None


# 2026-12-25 blind rescore v5 item 4 was 0/3 even at 15,259 chars:
# per-forecaster sections are ~91% of a 24,612-char comment and
# repeat the same structure 3x, including prompt-compliance echo
# paragraphs (items 9-12) that also caused item-24 contradictions.
# Mechanical compression, identical for every question: drop the
# compliance-echo paragraphs, cap kept paragraphs, keep mandatory
# labelled paragraphs (base rate / falsifier / synthesis / etc.)
# and the final percentile lines. Section order (SUMMARY index 0)
# is untouched; idempotent via the truncation note.
_FORECASTER_SPLIT_RE = re.compile(
    r"(?m)(?=^## R\d+: Forecaster \d+ Reasoning)"
)
_META_ECHO_RE = re.compile(
    r"^\s*(?:\(?\d+\)?\.?\s*)?(No extreme conditionals|"
    r"No invented arithmetic|Date and fact discipline|"
    r"No invented resolution rules)\b"
)
_KEEP_PARA_RE = re.compile(
    r"^\s*(?:\(?\d+\)?\.?\s*)?(Opening block|Base rate|"
    r"Why this case|Falsifier|The single largest|Largest unresolved|"
    r"Synthesis|Resolution check|Uncertainty type)\b"
    r"|Conclusion:|Percentile \d+:|Final probability"
)
_TRUNC_NOTE = "[truncated for readability; aggregated conclusion at top]"


def _truncate_para(para: str, limit: int) -> str:
    if len(para) <= limit or para.rstrip().endswith("[…]"):
        return para
    cut = para.rfind(". ", 0, limit)
    return para[: cut + 1 if cut > limit * 0.4 else limit].rstrip() + " […]"


def _compress_forecaster_section(
    section: str, cap: int, para_cap: int = 700
) -> str:
    if len(section) <= cap or _TRUNC_NOTE in section:
        return section
    paras = section.split("\n\n")
    kept = []
    total = 0
    changed = False
    for i, para in enumerate(paras):
        if not para.strip():
            continue
        if i > 0 and _META_ECHO_RE.match(para):
            changed = True
            continue
        keep = i == 0 or bool(_KEEP_PARA_RE.search(para[:200]))
        if not keep:
            changed = True
            continue
        limit = max(900, para_cap * 2) if i == 0 else para_cap
        truncated = _truncate_para(para, limit)
        if truncated != para:
            changed = True
            para = truncated
        kept.append(para)
        total += len(para) + 2
    if not changed:
        return section
    return "\n\n".join(kept).rstrip() + f"\n\n{_TRUNC_NOTE}\n"


# v5/v6: item 4 still 0/3 at ~13k chars (2026-12-26), cap 9,000
# and non-labelled paragraphs are dropped outright.
def compress_explanation(text: str, total_cap: int = 9000) -> str:
    if not text or len(text) <= total_cap:
        # Short comments are left exactly as generated.
        return text
    out = text
    for cap, para_cap in ((2600, 600), (2000, 450), (1500, 350)):
        parts = _FORECASTER_SPLIT_RE.split(text)
        out = "".join(
            _compress_forecaster_section(part, cap, para_cap)
            if part.startswith("## R")
            else part
            for part in parts
        )
        if len(out) <= total_cap:
            return out
    return out


def prepend_opening_block(explanation: str, final_value: str | None = None) -> str:
    """Copy the first opening 3-line block to the comment top.

    Returns the explanation unchanged when it is empty, when the
    block is already at the top (before any SUMMARY), or when no
    complete block can be extracted. When final_value is given, the
    opening Conclusion line carries that aggregated value instead of
    the first forecaster's individual conclusion (v5 item 1).
    The result is passed through compress_explanation (v5 item 4).
    """
    text = explanation or ""
    if not text.strip():
        return text
    head = text[:800]
    if _OPENING_HEADING in head:
        return compress_explanation(text)  # already applied (idempotent)
    labels = ("Conclusion:", "Decisive factor:", "Reversal condition:")
    positions = [head.find(label) for label in labels]
    summary_at = head.upper().find("SUMMARY")
    if all(pos >= 0 for pos in positions) and (
        summary_at < 0 or max(positions) < summary_at
    ):
        return compress_explanation(text)
    match = _OPENING_BLOCK_RE.search(text)
    if match is None:
        return compress_explanation(text)
    parts = []
    for name in ("conclusion", "decisive", "reversal"):
        part = " ".join(match.group(name).split()).strip(" *")
        if not part or len(part) > 600 or "#" in part:
            return compress_explanation(text)
        parts.append(part)
    if "\n\n" in match.group("conclusion") + match.group("decisive"):
        return compress_explanation(text)
    conclusion = final_value if final_value else parts[0]
    opening = (
        f"{_OPENING_HEADING}\n"
        f"Conclusion: {conclusion}\n"
        f"Decisive factor: {parts[1]}\n"
        f"Reversal condition: {parts[2]}\n\n"
    )
    stripped = text.lstrip()
    first_line, sep, rest = stripped.partition("\n")
    if first_line.lstrip().startswith("#"):
        # Keep the SUMMARY heading as section index 0 (framework
        # requirement); the opening block goes right under it.
        return compress_explanation(
            first_line + sep + opening + rest.lstrip("\n")
        )
    return compress_explanation(opening + stripped)


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    # 2026-12-13: parser validation samples 2->1 and binary regex fast
    # path below cut LLM calls per binary question from ~9-10 to 3
    # (3 predictions, no parser/summarizer calls), inside the shared
    # OpenRouter free quota (50/day). Duet review 2026-12-12 (P0).
    _structure_output_validation_samples = 1

    # Duet review 2026-12-12: 3 fabricated citations/dates in posted
    # comments while researcher=no_research. Forbid inventing sources.
    # 2026-12-23 blind rescore (avg 0.22, quality standard v2 trigger):
    # base rate, falsifier, and update direction were missing in all
    # 3 sampled comments. Require them explicitly; "unknown" is an
    # acceptable base rate, an invented one is not.
    _NO_FABRICATION = (
        "Grounding rules: the research section above may be empty. "
        "Never invent articles, sources, statistics, current values, "
        "or dates, and never cite anything not shown above. If you do "
        "not know a current value, say so explicitly and widen your "
        "uncertainty instead of guessing a precise figure. "
        "Structure the rationale with short headings and include: "
        "(1) Base rate: the reference class and its rate with "
        "numerator/denominator/period if you actually know them, or "
        "the explicit sentence 'Base rate unknown' plus a "
        "decomposition into smaller steps; never state a base-rate "
        "figure you cannot source from the text above. "
        "(2) Why this case differs from the base rate, and in which "
        "direction that moves the forecast. "
        "(3) Falsifier: one concrete event or value WITH an explicit "
        "deadline date (e.g. 'if X exceeds Y by 2027-01-01') that "
        "would change your forecast, and roughly how far it would "
        "move; a falsifier without a deadline does not count. "
        "(4) The single largest unresolved uncertainty. "
        "Before finishing, run a consistency check: every number in "
        "the rationale must agree with the final probability (no "
        "percentage that contradicts it), and the same term must mean "
        "the same thing throughout; fix any mismatch instead of "
        "leaving both versions in. "
        "Do not use precise-looking numbers (e.g. 34.7%) without "
        "showing where they came from. Keep the rationale under "
        "550 words. "
        # 2026-12-23 v2 blind rescore (avg 0.652, 0 disqualifying;
        # items 1,2,12,19 at 0/3 and 16,17,23,24 at 1/3, revision
        # trigger met): require the missing pieces explicitly.
        "Also include, each under its own short heading: "
        "(5) Opening block: start with exactly three short lines "
        "before any heading or detail: 'Conclusion: <figure>. "
        "Decisive factor: <the single strongest reason>. "
        "Reversal condition: <what would flip this forecast>'. "
        "Do not bury this block after background text. "
        "(6) Synthesis: separate the outside view (base rate), "
        "the inside view (this case's evidence), and one line on "
        "how you combined them into the final figure and why that "
        "weighting, rather than a simple average. "
        "(7) Resolution check: restate in your own words the "
        "exact metric, definition, and deadline that resolve this "
        "question, flag any ambiguous case (ties, edge readings), "
        "and add one line on publication lag: whether an event "
        "just before the deadline would actually be announced or "
        "recorded in time to count. "
        "(8) Uncertainty type: state which part of your "
        "uncertainty is missing information that could be "
        "resolved and which part is inherent randomness that "
        "cannot. "
        "(9) No extreme conditionals: never write 0% or 100% "
        "(or '~0%'/'~100%') for a conditional outcome, and keep "
        "words consistent with numbers (15% is not 'almost "
        "impossible', 75% is not 'almost certain'); leave room "
        "for announcement delays, edge readings, and surprises. "
        "(10) No invented arithmetic: do not multiply or add "
        "percentages (e.g. '20% x 50% = 10%') unless each factor "
        "is justified in the text; round final figures to whole "
        "percents unless the extra precision is earned. "
        "(11) Date and fact discipline: before stating any date "
        "or current fact, check it against the question text and "
        "today's date above; if you cannot verify it from the "
        "text above, label it as an assumption instead of "
        "stating it as fact, and never rewrite the resolution "
        "criteria. "
        # 2026-12-24 blind rescore v4: items 9 and 24 at 1/3 from
        # invented counting rules and void conditions that are not
        # in the resolution criteria.
        "(12) No invented resolution rules: never state a "
        "counting method, void condition, exception, or "
        "definition that is not written in the question text or "
        "its resolution criteria as if it were the rule. If how "
        "an edge case would be counted is not stated above, say "
        "it is not stated and label any working assumption "
        "explicitly as an assumption ('Assumption: ...'), "
        "instead of presenting it as settled."
    )

    @staticmethod
    def _extract_binary_probability(reasoning: str) -> float | None:
        """Last 'Probability: ZZ%' in the reasoning, as a decimal."""
        matches = re.findall(
            r"Probability:\s*(\d+(?:\.\d+)?)\s*%", reasoning, re.IGNORECASE
        )
        if not matches:
            return None
        value = float(matches[-1]) / 100.0
        if not 0.0 <= value <= 1.0:
            return None
        return max(0.01, min(0.99, value))

    # 2026-12-23 Duet batch42 item 2: with researcher=no_research the
    # summarizer was still invoked on empty research and its placeholder
    # reply ("The research content was not included...") was posted as
    # the Research Summary (post 47055). Never summarize empty research,
    # and omit the Research Summary section when there is no summary.
    async def summarize_research(self, question, research: str) -> str:
        if not (research or "").strip():
            return ""
        return await super().summarize_research(question, research)

    @classmethod
    def _format_and_expand_research_summary(
        cls, report_number, report_type, predicted_research
    ) -> str:
        text = super()._format_and_expand_research_summary(
            report_number, report_type, predicted_research
        )
        if not (predicted_research.summary_report or "").strip():
            text = text.split("### Research Summary")[0].rstrip() + "\n"
        return text

    # 2026-12-23 Duet batch57 item 1: zero-comment pre-check on the
    # Actions path too (previously local runner only). The framework
    # publishes inside _run_individual_question when
    # publish_reports_to_metaculus is True, before the explanation
    # can be inspected. So run the framework with publishing off,
    # then publish each report manually only if its explanation is
    # non-empty. A forecast with an empty reasoning comment is
    # never posted. This is a pipeline-internal automatic check on
    # comment presence only: the prediction value is never read,
    # edited, or re-run, and no human inspects individual forecasts.
    async def forecast_questions(
        self, questions, return_exceptions: bool = False
    ):
        if not self.publish_reports_to_metaculus:
            return await super().forecast_questions(
                questions, return_exceptions
            )
        self.publish_reports_to_metaculus = False
        try:
            reports = await super().forecast_questions(
                questions, return_exceptions
            )
        finally:
            self.publish_reports_to_metaculus = True
        for report in reports:
            if isinstance(report, BaseException):
                continue
            explanation = getattr(report, "explanation", "") or ""
            if not explanation.strip():
                logger.warning(
                    "Empty reasoning comment; forecast NOT published "
                    "(zero-comment pre-check, batch57-1)"
                )
                continue
            # 2026-12-24 blind rescore v4 item 1: fixed formatting
            # step, same for every question (see prepend_opening_block).
            report.explanation = prepend_opening_block(
                explanation, final_value=format_final_value(report)
            )
            await report.publish_report_to_metaculus(
                metaculus_client=self.metaculus_client
            )
        return reports

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            {self._NO_FABRICATION}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        fast = self._extract_binary_probability(reasoning)
        if fast is not None:
            logger.info(
                f"Forecasted URL {question.page_url} with prediction: "
                f"{fast} (regex fast path, no parser call)."
            )
            return ReasonedPrediction(prediction_value=fast, reasoning=reasoning)
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            {self._NO_FABRICATION}

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            {self._NO_FABRICATION}

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = self._clamp_percentiles_to_bounds(
            percentile_list, question
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    @staticmethod
    def _clamp_percentiles_to_bounds(
        percentile_list: list[Percentile], question: NumericQuestion
    ) -> list[Percentile]:
        """Keep declared percentiles inside the question's nominal bounds.

        Evidence (2026-12-22): the first two resolved discrete forecasts
        placed 34% and 39% of their probability mass outside the nominal
        range (CDF at the lower bound 0.23/0.25, at the upper bound
        0.89/0.86) and scored spot_peer -84.87 and -62.01 despite medians
        near the resolution. Clamping each declared percentile value into
        [nominal_lower, nominal_upper] caps the outside mass at the tail
        beyond the extreme declared percentiles (~10% each side) instead
        of letting an over-wide model distribution waste a third of its
        mass outside the range the question creator set. This is a
        deterministic calibration step applied to every numeric/discrete
        forecast; it never looks at any individual outcome.
        """
        lower = (
            question.nominal_lower_bound
            if question.nominal_lower_bound is not None
            else question.lower_bound
        )
        upper = (
            question.nominal_upper_bound
            if question.nominal_upper_bound is not None
            else question.upper_bound
        )
        if lower is None or upper is None or lower > upper:
            return percentile_list
        clamped = [
            Percentile(
                percentile=p.percentile,
                value=min(max(p.value, lower), upper),
            )
            for p in sorted(percentile_list, key=lambda p: p.percentile)
        ]
        # Preserve monotonicity even if the parsed values were unordered.
        for i in range(1, len(clamped)):
            if clamped[i].value < clamped[i - 1].value:
                clamped[i] = Percentile(
                    percentile=clamped[i].percentile,
                    value=clamped[i - 1].value,
                )
        return clamped

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            {self._NO_FABRICATION}

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # 2026-12-24: pin the same free model + no_research as the local
    # runner. Framework defaults picked openai/gpt-4o-search-preview as
    # researcher, which OpenRouter discontinued (404, Actions run #49,
    # question 47250). Defaults are also paid models; never use them.
    free_llm = GeneralLlm(
        model="openrouter/nvidia/nemotron-3.5-lightning:free",
        temperature=0.3,
        timeout=120,
        allowed_tries=2,
    )
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,  # 2026-12-14: 5->3, free quota (see fork commit bd418616)
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": free_llm,
            "summarizer": free_llm,
            "researcher": "no_research",
            "parser": free_llm,
        },
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    try:
        template_bot.log_report_summary(forecast_reports)
    except Exception as e:  # logging must never fail a run after publish
        logger.warning(f"log_report_summary failed (non-fatal): {e}")
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
