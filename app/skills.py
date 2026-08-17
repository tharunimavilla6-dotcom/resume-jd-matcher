"""
Lightweight skill-taxonomy used for gap analysis between a resume and a
job description. This is intentionally a curated keyword list rather than
an NLP entity extractor — it's fast, dependency-free, and easy to extend.
In a production system this would be swapped for a trained NER model or
a maintained skills ontology (e.g. ESCO, LinkedIn Skills Graph).
"""

SKILL_TAXONOMY = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "scala", "kotlin", "swift", "ruby", "php", "sql",
    # Web / Frontend
    "react", "angular", "vue", "next.js", "node.js", "express", "html", "css",
    "tailwind", "redux", "graphql", "rest api", "restful",
    # Backend / Frameworks
    "spring", "spring boot", "django", "flask", "fastapi", ".net", "microservices",
    # Data / ML / AI
    "spark", "kafka", "airflow", "hadoop", "pandas", "numpy", "pytorch",
    "tensorflow", "scikit-learn", "machine learning", "deep learning", "nlp",
    "llm", "large language model", "langchain", "langgraph", "rag",
    "retrieval augmented generation", "vector database", "embeddings",
    "mlops", "data engineering", "etl", "data pipeline", "prompt engineering",
    "agentic ai", "ai agents", "mcp", "model context protocol",
    # Cloud / DevOps / Infra
    "aws", "azure", "gcp", "kubernetes", "k8s", "docker", "terraform",
    "ansible", "ci/cd", "jenkins", "github actions", "devops", "ecs", "eks",
    "lambda", "s3", "ec2", "cloudformation",
    # Data stores
    "postgres", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "dynamodb", "cassandra", "pgvector", "pinecone", "faiss",
    # Practices
    "agile", "scrum", "tdd", "unit testing", "system design",
    "distributed systems", "api design", "oauth", "rbac", "encryption",
    "observability", "monitoring", "grafana", "prometheus", "datadog",
]


def extract_skills(text: str) -> set[str]:
    """Case-insensitive substring match against the taxonomy.

    Substring matching over a curated list beats naive tokenization here
    because many skills are multi-word ("machine learning", "spring boot").
    """
    lowered = text.lower()
    found = set()
    for skill in SKILL_TAXONOMY:
        if skill in lowered:
            found.add(skill)
    return found
