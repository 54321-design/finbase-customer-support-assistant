"""Central configuration and FinBase document registry."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, Any, List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent  # backend/

# Official metadata for the six supplied FinBase knowledge-base PDFs.
# Effective dates and document codes were verified directly from page 1 of each PDF.
DOCUMENT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "sample_1.pdf": {
        "title": "FinBase Fixed Deposits & Wealth Products Master Guidelines",
        "short_name": "Fixed Deposits & Wealth",
        "category": "fixed_deposits_wealth",
        "document_code": "FB-POL-FDW-2026-V3",
        "effective_date": "2026-10-01",
        "authority": "FinBase Wealth Management & Treasury Committee",
        "keywords": [
            "fixed deposit", "fd", "tenure", "senior citizen", "premature", "liquidation",
            "tds", "15g", "15h", "mutual fund", "sip", "digital gold", "silver",
            "mmtc", "dicgc", "insured", "wealth", "crypto", "bitcoin", "ethereum",
            "agricultural", "farmland", "intraday", "f&o", "chit fund", "compounding",
        ],
    },
    "sample_2.pdf": {
        "title": "FinBase Payments, UPI & Refund Settlement SOP",
        "short_name": "Payments, UPI & Refunds",
        "category": "payments_upi",
        "document_code": "FB-SOP-PAY-2026-V4",
        "effective_date": "2026-10-01",
        "authority": "FinBase Payments & Settlement Compliance Division",
        "keywords": [
            "upi", "pin reset", "cooling period", "auto-reversal", "reversal", "refund",
            "failed transaction", "t+2", "t+1", "t+5", "compensation", "u69", "u16", "u30",
            "u88", "chargeback", "dispute", "provisional credit", "npci", "p2p", "p2m",
            "mandate", "qr", "utr", "123pay",
        ],
    },
    "sample_3.pdf": {
        "title": "FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement",
        "short_name": "Credit Cards",
        "category": "credit_cards",
        "document_code": "FB-POL-CC-2026-V5",
        "effective_date": "2026-10-01",
        "authority": "FinBase Cards & Payments Governance Board",
        "keywords": [
            "credit card", "neo", "luxe", "metal", "annual fee", "joining fee",
            "cashback", "lounge", "priority pass", "forex", "foreign currency", "markup",
            "grace period", "minimum amount due", "mad", "3.49", "41.88", "cash advance",
            "card replacement", "over-limit", "late payment fee", "limit enhancement",
            "freeze card", "visa", "rupay",
        ],
    },
    "sample_4.pdf": {
        "title": "FinBase Digital Savings Accounts & Banking Operations Manual",
        "short_name": "Savings Accounts & Banking",
        "category": "savings_banking",
        "document_code": "FB-POL-SAV-2026-V3",
        "effective_date": "2026-10-01",
        "authority": "FinBase Retail Banking & Compliance Committee",
        "keywords": [
            "savings account", "zero balance", "zero-balance", "mab", "minimum balance",
            "debit card", "virtual debit", "physical debit", "atm", "imps", "neft", "rtgs",
            "account closure", "interest slab", "quarterly", "sweep", "nominee",
        ],
    },
    "sample_5.pdf": {
        "title": "FinBase Personal Loans Master Policy & Operational Manual",
        "short_name": "Personal Loans",
        "category": "personal_loans",
        "document_code": "FB-POL-PL-2026-V4",
        "effective_date": "2026-10-01",
        "authority": "FinBase Credit & Underwriting Risk Committee",
        "keywords": [
            "personal loan", "foreclosure", "part-prepayment", "prepayment", "cibil",
            "experian", "processing fee", "emi", "bounce", "penal interest", "noc",
            "foir", "dti", "pl-micro", "pl-core", "pl-prime", "pl-executive", "salary",
            "salaried", "self-employed", "apr", "loan amount", "grievance", "nach",
        ],
    },
    "sample_6.pdf": {
        "title": "FinBase KYC Verification, Compliance & Security Master Document",
        "short_name": "KYC, Compliance & Security",
        "category": "kyc_security",
        "document_code": "FB-POL-KYC-SEC-2026-V5",
        "effective_date": "2026-10-01",
        "authority": "FinBase Chief Information Security Officer (CISO) & Legal Compliance",
        "keywords": [
            "kyc", "video kyc", "v-kyc", "ovd", "aadhaar", "pan card", "passport",
            "driving license", "voter id", "dormant", "inactive", "reactivate",
            "zero liability", "fraud", "helpline", "1800", "2fa", "aes-256", "tls 1.3",
            "cert-in", "minimum kyc", "full kyc", "geolocation", "gps",
        ],
    },
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: str = "gemini"  # "gemini" | "openai" | "extractive"
    llm_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    openai_base_url: str = "https://api.openai.com/v1"

    # Embedding & vector store
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_db_path: str = str(BASE_DIR / "vector_store")
    data_dir: str = str(BASE_DIR / "data")
    collection_name: str = "finbase_knowledge_base"

    # Chunking & retrieval
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 4
    enable_hybrid_search: bool = True
    enable_deduplication: bool = True
    enable_metadata_routing: bool = True
    similarity_threshold: float = 0.35

    # Server
    frontend_url: str = "http://localhost:5173"
    log_level: str = "INFO"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (BASE_DIR / p).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_vector_db_path(self) -> Path:
        return self.resolve_path(self.vector_db_path)

    @property
    def effective_api_key(self) -> str:
        if self.llm_provider == "gemini":
            return (self.llm_api_key or self.gemini_api_key).strip()
        if self.llm_provider == "openai":
            return (self.llm_api_key or self.openai_api_key).strip()
        return self.llm_api_key.strip()

    @property
    def cors_origins(self) -> List[str]:
        origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
        for origin in self.frontend_url.split(","):
            cleaned = origin.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
