"""Query understanding and rewriting module for literature review question-answering.

Recognizes research paper query intents (contributions, methodology, datasets,
results, limitations, etc.), extracts paper entities, and produces retrieval-oriented
representations with section preferences.
"""

from dataclasses import dataclass, field
from enum import Enum
import re


class QueryIntent(str, Enum):
    CONTRIBUTION = "contribution"
    METHODOLOGY = "methodology"
    ARCHITECTURE = "architecture"
    DATASET = "dataset"
    RESULTS = "results"
    LIMITATIONS = "limitations"
    COMPARISON = "comparison"
    MOTIVATION = "motivation"
    GENERAL = "general"


@dataclass
class QueryAnalysisResult:
    original_query: str
    primary_intent: QueryIntent
    retrieval_query: str
    expanded_terms: list[str] = field(default_factory=list)
    preferred_sections: list[str] = field(default_factory=list)
    penalized_sections: list[str] = field(default_factory=list)
    extracted_entities: list[str] = field(default_factory=list)


# Intent patterns and definitions
_INTENT_PATTERNS: list[tuple[QueryIntent, list[str]]] = [
    (
        QueryIntent.CONTRIBUTION,
        [
            r"\bcontributions?\b",
            r"\bnovelty\b",
            r"\bwhat\s+(?:did\s+)?the\s+authors?\s+(?:propose|introduce|present)\b",
            r"\bkey\s+(?:innovations?|takeaways?)\b",
            r"\bwhat\s+(?:is|are)\s+the\s+main\s+contribution\b",
            r"\bmain\s+advance\b",
        ],
    ),
    (
        QueryIntent.LIMITATIONS,
        [
            r"\blimitations?\b",
            r"\bweaknesses?\b",
            r"\bdrawbacks?\b",
            r"\bfailure\s+cases?\b",
            r"\bfuture\s+work\b",
            r"\bshortcomings?\b",
            r"\bbottlenecks?\b",
        ],
    ),
    (
        QueryIntent.DATASET,
        [
            r"\bdatasets?\b",
            r"\bdata\s+used\b",
            r"\bbenchmarks?\b",
            r"\bcorpus\b",
            r"\btraining\s+data\b",
            r"\bevaluation\s+(?:data|set|benchmark)\b",
            r"\bwhat\s+data\b",
        ],
    ),
    (
        QueryIntent.RESULTS,
        [
            r"\bkey\s+findings?\b",
            r"\bexperimental\s+results?\b",
            r"\bfindings?\b",
            r"\bresults?\b",
            r"\bperformance\b",
            r"\baccuracy\b",
            r"\bevaluation\s+results?\b",
            r"\bscores?\b",
            r"\bhow\s+well\s+does\b",
        ],
    ),
    (
        QueryIntent.ARCHITECTURE,
        [
            r"\barchitecture\b",
            r"\bmodel\s+design\b",
            r"\bparameters?\b",
            r"\bmodel\s+size\b",
            r"\blayers?\b",
            r"\bneural\s+network\b",
            r"\bcomponents?\b",
        ],
    ),
    (
        QueryIntent.METHODOLOGY,
        [
            r"\bmethodology\b",
            r"\bproposed\s+method\b",
            r"\bmethod\b",
            r"\bapproach\b",
            r"\bhow\s+does\s+(?:it|the\s+method)\s+work\b",
            r"\btraining\s+recipe\b",
            r"\balgorithm\b",
            r"\btechnique\b",
            r"\bframework\b",
            r"\bprocess\b",
        ],
    ),
    (
        QueryIntent.COMPARISON,
        [
            r"\bdiffers?\s+from\b",
            r"\bcompare\b",
            r"\bcompared\s+to\b",
            r"\bprevious\s+approaches?\b",
            r"\bprior\s+work\b",
            r"\bexisting\s+methods?\b",
            r"\bbaselines?\b",
            r"\bversus\b",
            r"\bvs\.?\b",
        ],
    ),
    (
        QueryIntent.MOTIVATION,
        [
            r"\bwhy\s+did\s+the\s+authors\b",
            r"\bmotivation\b",
            r"\bproblem\s+statement\b",
            r"\bproblem\s+addressed\b",
            r"\bgoal\s+of\s+the\s+paper\b",
            r"\brationale\b",
        ],
    ),
]

_INTENT_CONFIGS: dict[QueryIntent, dict[str, list[str]]] = {
    QueryIntent.CONTRIBUTION: {
        "expansion": [
            "technical contributions",
            "introduced",
            "novel method",
            "proposed architecture",
            "capabilities",
            "key innovations",
            "findings",
        ],
        "preferred": ["contributions", "introduction", "abstract", "conclusion"],
        "penalized": ["contributors", "acknowledgments", "references", "appendix"],
    },
    QueryIntent.METHODOLOGY: {
        "expansion": [
            "methodology",
            "proposed approach",
            "technique",
            "algorithm",
            "training recipe",
            "implementation",
        ],
        "preferred": ["methodology", "architecture", "approach", "introduction", "experiments"],
        "penalized": ["contributors", "acknowledgments", "references", "appendix"],
    },
    QueryIntent.ARCHITECTURE: {
        "expansion": [
            "architecture",
            "model components",
            "parameters",
            "layers",
            "structure",
            "variants",
        ],
        "preferred": ["methodology", "architecture", "approach", "introduction"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
    QueryIntent.DATASET: {
        "expansion": [
            "dataset",
            "corpus",
            "benchmarks",
            "evaluation dataset",
            "training data",
            "test set",
        ],
        "preferred": ["dataset", "experiments", "evaluation", "results"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
    QueryIntent.RESULTS: {
        "expansion": [
            "results",
            "key findings",
            "experimental evaluation",
            "performance metrics",
            "accuracy",
            "comparison",
        ],
        "preferred": ["results", "experiments", "evaluation", "discussion", "conclusion"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
    QueryIntent.LIMITATIONS: {
        "expansion": [
            "limitations",
            "weaknesses",
            "drawbacks",
            "future work",
            "challenges",
            "failure cases",
        ],
        "preferred": ["limitations", "discussion", "conclusion"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
    QueryIntent.COMPARISON: {
        "expansion": [
            "comparison",
            "prior work",
            "previous approaches",
            "baseline models",
            "differs from",
            "advantages",
        ],
        "preferred": ["related work", "results", "introduction", "experiments"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
    QueryIntent.MOTIVATION: {
        "expansion": [
            "motivation",
            "problem statement",
            "challenges",
            "goals",
            "why chosen",
            "addressed",
        ],
        "preferred": ["introduction", "background", "abstract", "motivation"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
    QueryIntent.GENERAL: {
        "expansion": [],
        "preferred": ["abstract", "introduction", "conclusion", "methodology"],
        "penalized": ["contributors", "acknowledgments", "references"],
    },
}

_ENTITY_PATTERN = re.compile(r"\b([A-Z][a-zA-Z0-9]*(?:[-_\s][A-Z0-9][a-zA-Z0-9]*)*)\b")


def extract_query_entities(query: str) -> list[str]:
    """Extract proper nouns, acronyms, or specific model/method names from the question."""
    candidates = _ENTITY_PATTERN.findall(query)
    # Filter out common sentence starters
    stop_starts = {"What", "Why", "How", "When", "Where", "Which", "Is", "Are", "Does", "Do", "The", "In", "For"}
    entities = [c.strip() for c in candidates if c.strip() and c.strip() not in stop_starts]
    return list(dict.fromkeys(entities))


def classify_query_intent(query: str) -> QueryIntent:
    """Classify the user question into a recognized scientific query intent."""
    lower_query = query.lower()
    for intent, patterns in _INTENT_PATTERNS:
        for pat in patterns:
            if re.search(pat, lower_query):
                return intent
    return QueryIntent.GENERAL


def analyze_query(query: str) -> QueryAnalysisResult:
    """Perform full query understanding, intent detection, entity extraction, and query rewriting."""
    cleaned_query = query.strip()
    intent = classify_query_intent(cleaned_query)
    entities = extract_query_entities(cleaned_query)

    config = _INTENT_CONFIGS.get(intent, _INTENT_CONFIGS[QueryIntent.GENERAL])
    expansions = config["expansion"]
    preferred = config["preferred"]
    penalized = config["penalized"]

    # Construct retrieval-oriented query
    # Combines user query + top expansion keywords + extracted entities for maximum semantic signal
    if expansions:
        # Keep query concise but rich in retrieval terms
        expansion_suffix = " ".join(expansions[:4])
        retrieval_query = f"{cleaned_query} ({expansion_suffix})"
    else:
        retrieval_query = cleaned_query

    return QueryAnalysisResult(
        original_query=cleaned_query,
        primary_intent=intent,
        retrieval_query=retrieval_query,
        expanded_terms=expansions,
        preferred_sections=preferred,
        penalized_sections=penalized,
        extracted_entities=entities,
    )
