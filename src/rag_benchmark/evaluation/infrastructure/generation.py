import collections
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple
from dotenv import load_dotenv

from rag_benchmark.evaluation.domain.base import EvaluationBase
from rag_benchmark.evaluation.domain.schemas import (
    EvaluationSample,
    GenerationPrediction,
    GenerationScorecard,
)

# Load environment variables (supports .env.dev and .env)
load_dotenv(".env.dev")
load_dotenv(".env")


class GenerationEvaluator(EvaluationBase):
    """
    Evaluates grounded generative answer quality across:
    1. Grounding & Faithfulness (Gemini LLM-as-a-judge)
    2. Answer Correctness, Relevancy, and Completeness (Gemini LLM-as-a-judge)
    3. Lexical & Overlap Metrics: Exact Match, Token F1, ROUGE-1, ROUGE-2, ROUGE-L
    4. Semantic Embedding Similarity (Cosine similarity against gold answer)
    5. Enterprise Citation Precision/Recall/F1 and Refusal Accuracy
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        judge_model: str = "gemini-3.5-flash-lite",
        enable_llm_judge: bool = True,
    ) -> None:
        self.api_key = (
            api_key
            or os.getenv("GOOGLE_GEMENI_API_KEY")
            or os.getenv("GOOGLE_GEMINI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        self.judge_model = judge_model
        self.enable_llm_judge = enable_llm_judge
        self._client = None
        self._embedder = None

        if self.enable_llm_judge and self.api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"[Warning] Failed to initialize Google GenAI Judge: {e}")

    @property
    def embedder(self):
        """Lazy-loads SentenceTransformer for semantic cosine similarity."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            except Exception as e:
                print(f"[Warning] Could not initialize SentenceTransformer for semantic similarity: {e}")
        return self._embedder

    def evaluate(
        self,
        predictions: List[GenerationPrediction],
        ground_truth: List[EvaluationSample],
    ) -> GenerationScorecard:
        if not predictions or not ground_truth:
            return GenerationScorecard()

        truth_map: Dict[str, EvaluationSample] = {
            s.question_id: s for s in ground_truth
        }

        total_queries = 0
        total_latency = 0.0

        # Citations & Refusals
        total_cit_precision = 0.0
        total_cit_recall = 0.0
        total_cit_f1 = 0.0
        correct_refusals = 0
        refusal_eligible = 0

        # Deterministic Lexical & Overlap Metrics
        total_em = 0.0
        total_token_f1 = 0.0
        total_rouge_1 = 0.0
        total_rouge_2 = 0.0
        total_rouge_l = 0.0
        gold_answer_queries = 0

        # Semantic Similarity
        semantic_sim_scores: List[float] = []

        # LLM Judge Scores
        faithfulness_scores: List[float] = []
        correctness_scores: List[float] = []
        relevancy_scores: List[float] = []
        completeness_scores: List[float] = []

        for pred in predictions:
            sample = truth_map.get(pred.question_id)
            if not sample:
                continue

            total_queries += 1
            total_latency += getattr(pred, "latency_ms", 0.0)

            # 1. Citation Precision, Recall, F1
            p, r, f1 = self.compute_citation_metrics(
                cited_ids=pred.cited_doc_ids,
                expected_ids=sample.expected_doc_ids,
            )
            total_cit_precision += p
            total_cit_recall += r
            total_cit_f1 += f1

            # 2. Refusal Accuracy
            is_refusal = "information not found" in pred.generated_answer.lower()
            if not sample.expected_doc_ids:
                refusal_eligible += 1
                if is_refusal:
                    correct_refusals += 1

            # 3. Deterministic Text Metrics (against sample.gold_answer)
            if sample.gold_answer and not is_refusal:
                gold_answer_queries += 1
                total_em += self.compute_exact_match(pred.generated_answer, sample.gold_answer)
                total_token_f1 += self.compute_token_f1(pred.generated_answer, sample.gold_answer)
                r1, r2, rl = self.compute_rouge_scores(pred.generated_answer, sample.gold_answer)
                total_rouge_1 += r1
                total_rouge_2 += r2
                total_rouge_l += rl

                # Semantic Cosine Similarity
                sim = self.compute_semantic_similarity(pred.generated_answer, sample.gold_answer)
                if sim is not None:
                    semantic_sim_scores.append(sim)

            # 4. LLM Judge Evaluation
            if self._client and not is_refusal and pred.context_text:
                judge_res = self.judge_generation(
                    query=sample.question,
                    context=pred.context_text,
                    gold_answer=sample.gold_answer or "",
                    answer_facts=sample.answer_facts or [],
                    answer=pred.generated_answer,
                )
                if judge_res:
                    if "faithfulness_score" in judge_res:
                        faithfulness_scores.append(judge_res["faithfulness_score"])
                    if "answer_correctness" in judge_res:
                        correctness_scores.append(judge_res["answer_correctness"])
                    if "answer_relevancy" in judge_res:
                        relevancy_scores.append(judge_res["answer_relevancy"])
                    if "answer_completeness" in judge_res:
                        completeness_scores.append(judge_res["answer_completeness"])

        avg_faith = (
            sum(faithfulness_scores) / len(faithfulness_scores)
            if faithfulness_scores
            else 0.0
        )
        avg_hallucination = round(1.0 - avg_faith, 4) if faithfulness_scores else 0.0

        return GenerationScorecard(
            # Grounding & Integrity
            faithfulness=round(avg_faith, 4),
            hallucination_rate=avg_hallucination,
            refusal_accuracy=round(
                correct_refusals / refusal_eligible if refusal_eligible > 0 else 1.0, 4
            ),
            # LLM Judge Metrics
            answer_correctness=round(sum(correctness_scores) / len(correctness_scores), 4)
            if correctness_scores
            else None,
            answer_relevancy=round(sum(relevancy_scores) / len(relevancy_scores), 4)
            if relevancy_scores
            else None,
            answer_completeness=round(sum(completeness_scores) / len(completeness_scores), 4)
            if completeness_scores
            else None,
            # Lexical & Text Overlap
            exact_match=round(total_em / gold_answer_queries, 4) if gold_answer_queries else 0.0,
            token_f1=round(total_token_f1 / gold_answer_queries, 4) if gold_answer_queries else 0.0,
            rouge_1=round(total_rouge_1 / gold_answer_queries, 4) if gold_answer_queries else 0.0,
            rouge_2=round(total_rouge_2 / gold_answer_queries, 4) if gold_answer_queries else 0.0,
            rouge_l=round(total_rouge_l / gold_answer_queries, 4) if gold_answer_queries else 0.0,
            semantic_similarity=round(sum(semantic_sim_scores) / len(semantic_sim_scores), 4)
            if semantic_sim_scores
            else None,
            # Citation Grounding
            citation_precision=round(total_cit_precision / total_queries, 4) if total_queries else 0.0,
            citation_recall=round(total_cit_recall / total_queries, 4) if total_queries else 0.0,
            citation_f1=round(total_cit_f1 / total_queries, 4) if total_queries else 0.0,
            # Telemetry
            avg_generation_latency_ms=round(total_latency / total_queries, 2) if total_queries else 0.0,
            total_queries=total_queries,
        )

    def judge_generation(
        self,
        query: str,
        context: str,
        gold_answer: str,
        answer_facts: List[str],
        answer: str,
        max_retries: int = 3,
    ) -> Optional[Dict[str, float]]:
        """
        Executes a consolidated multi-pillar LLM-as-a-judge evaluation via Gemini:
        1. Faithfulness (grounded in context)
        2. Answer Correctness (matches gold answer facts)
        3. Answer Relevancy (directly answers the query)
        4. Answer Completeness (fraction of answer_facts covered)
        """
        if not self._client:
            return None

        facts_str = "\n".join(f"- {f}" for f in answer_facts) if answer_facts else "- (None provided)"

        prompt = f"""You are an expert AI benchmark evaluation judge.
Evaluate the following generated answer across 4 key dimensions:

1. Faithfulness (0.0 to 1.0): Is the generated answer strictly grounded in and supported by the retrieved context?
2. Answer Correctness (0.0 to 1.0): Does the generated answer accurately match the factual information in the gold reference answer?
3. Answer Relevancy (0.0 to 1.0): Does the generated answer directly address the user query without irrelevant tangents?
4. Answer Completeness (0.0 to 1.0): What proportion of the reference key facts are covered by the generated answer?

User Query:
{query}

Retrieved Context:
{context[:3500]}

Reference Gold Answer:
{gold_answer[:2000]}

Reference Key Facts:
{facts_str}

Generated Answer:
{answer}

Respond ONLY with a JSON object in this exact schema:
{{
  "faithfulness_score": <float between 0.0 and 1.0>,
  "answer_correctness": <float between 0.0 and 1.0>,
  "answer_relevancy": <float between 0.0 and 1.0>,
  "answer_completeness": <float between 0.0 and 1.0>,
  "reasoning": "<short explanation>"
}}"""

        models_to_try = [self.judge_model]
        for fallback in ["gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]:
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        for model_name in models_to_try:
            for attempt in range(max_retries):
                try:
                    response = self._client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config={"response_mime_type": "application/json"},
                    )
                    text = response.text.strip()
                    match = re.search(r"\{.*\}", text, re.DOTALL)
                    if match:
                        data = json.loads(match.group(0))
                        return {
                            "faithfulness_score": float(data.get("faithfulness_score", 1.0)),
                            "answer_correctness": float(data.get("answer_correctness", 1.0)),
                            "answer_relevancy": float(data.get("answer_relevancy", 1.0)),
                            "answer_completeness": float(data.get("answer_completeness", 1.0)),
                        }
                except Exception as e:
                    err_str = str(e)
                    if "503" in err_str or "429" in err_str:
                        sleep_time = (2 ** attempt) * 1.5
                        time.sleep(sleep_time)
                        continue
                    else:
                        break

        print(f"[Warning] LLM Judge call failed across models: {models_to_try}")
        return None

    def judge_faithfulness(self, answer: str, context: str) -> Optional[float]:
        """Backward-compatible wrapper for single faithfulness call."""
        res = self.judge_generation(
            query="",
            context=context,
            gold_answer="",
            answer_facts=[],
            answer=answer,
        )
        return res.get("faithfulness_score") if res else None

    @staticmethod
    def normalize_text(text: str) -> str:
        """SQuAD standard text normalization."""
        text = text.lower()
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(text.split())

    @classmethod
    def compute_exact_match(cls, prediction: str, ground_truth: str) -> float:
        """Computes SQuAD normalized exact match."""
        if not prediction or not ground_truth:
            return 0.0
        return 1.0 if cls.normalize_text(prediction) == cls.normalize_text(ground_truth) else 0.0

    @classmethod
    def compute_token_f1(cls, prediction: str, ground_truth: str) -> float:
        """Computes SQuAD token-level F1 overlap score."""
        p_tokens = cls.normalize_text(prediction).split()
        g_tokens = cls.normalize_text(ground_truth).split()
        if not p_tokens or not g_tokens:
            return 1.0 if p_tokens == g_tokens else 0.0

        common = collections.Counter(p_tokens) & collections.Counter(g_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0

        precision = num_same / len(p_tokens)
        recall = num_same / len(g_tokens)
        return (2 * precision * recall) / (precision + recall)

    @classmethod
    def compute_rouge_scores(cls, prediction: str, ground_truth: str) -> Tuple[float, float, float]:
        """
        Computes ROUGE-1, ROUGE-2, and ROUGE-L (Longest Common Subsequence) F1 scores.
        """
        p_tokens = cls.normalize_text(prediction).split()
        g_tokens = cls.normalize_text(ground_truth).split()
        if not p_tokens or not g_tokens:
            return (0.0, 0.0, 0.0)

        # ROUGE-1
        common_1 = collections.Counter(p_tokens) & collections.Counter(g_tokens)
        same_1 = sum(common_1.values())
        r1 = (2 * (same_1 / len(p_tokens)) * (same_1 / len(g_tokens))) / ((same_1 / len(p_tokens)) + (same_1 / len(g_tokens))) if same_1 > 0 else 0.0

        # ROUGE-2
        if len(p_tokens) >= 2 and len(g_tokens) >= 2:
            p_bi = [tuple(p_tokens[i:i + 2]) for i in range(len(p_tokens) - 1)]
            g_bi = [tuple(g_tokens[i:i + 2]) for i in range(len(g_tokens) - 1)]
            common_2 = collections.Counter(p_bi) & collections.Counter(g_bi)
            same_2 = sum(common_2.values())
            pr2 = same_2 / len(p_bi)
            rc2 = same_2 / len(g_bi)
            r2 = (2 * pr2 * rc2) / (pr2 + rc2) if (pr2 + rc2) > 0 else 0.0
        else:
            r2 = 0.0

        # ROUGE-L (Longest Common Subsequence)
        m, n = len(p_tokens), len(g_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m):
            for j in range(n):
                dp[i + 1][j + 1] = dp[i][j] + 1 if p_tokens[i] == g_tokens[j] else max(dp[i + 1][j], dp[i][j + 1])
        lcs_len = dp[m][n]
        if lcs_len > 0:
            pr_l = lcs_len / m
            rc_l = lcs_len / n
            rl = (2 * pr_l * rc_l) / (pr_l + rc_l)
        else:
            rl = 0.0

        return round(r1, 4), round(r2, 4), round(rl, 4)

    def compute_semantic_similarity(self, prediction: str, ground_truth: str) -> Optional[float]:
        """Computes Cosine Similarity between embeddings of prediction and gold answer."""
        if not self.embedder or not prediction or not ground_truth:
            return None
        try:
            from sentence_transformers import util
            e1 = self.embedder.encode(prediction, convert_to_tensor=True)
            e2 = self.embedder.encode(ground_truth, convert_to_tensor=True)
            return float(util.cos_sim(e1, e2)[0][0])
        except Exception:
            return None

    @staticmethod
    def compute_citation_metrics(
        cited_ids: List[str],
        expected_ids: List[str],
    ) -> tuple[float, float, float]:
        if not expected_ids:
            return (1.0, 1.0, 1.0) if not cited_ids else (0.0, 1.0, 0.0)
        if not cited_ids:
            return 0.0, 0.0, 0.0

        cited_set = set(cited_ids)
        expected_set = set(expected_ids)
        tp = len(cited_set & expected_set)

        precision = tp / len(cited_set) if cited_set else 0.0
        recall = tp / len(expected_set) if expected_set else 0.0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return precision, recall, f1

    def get_metric_names(self) -> List[str]:
        return [
            "faithfulness",
            "hallucination_rate",
            "answer_correctness",
            "answer_relevancy",
            "answer_completeness",
            "exact_match",
            "token_f1",
            "rouge_1",
            "rouge_2",
            "rouge_l",
            "semantic_similarity",
            "citation_precision",
            "citation_recall",
            "citation_f1",
            "refusal_accuracy",
            "avg_generation_latency_ms",
        ]


# Backward-compatible alias
Generation = GenerationEvaluator

if __name__ == "__main__":
    evaluator = GenerationEvaluator()
    print(f"GenerationEvaluator initialized successfully (Judge client active: {evaluator._client is not None})")
    print(f"Supported metrics: {evaluator.get_metric_names()}")
