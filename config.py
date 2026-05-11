from pydantic import BaseModel, Field, field_validator, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr

# 1. Standardized Infrastructure Configs
class DatabaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = "./nyc_job_db"
    collection_name: str = "engineering_resume"

class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str = "chroma_default"
    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 32



class ParentSplitterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_size: int = Field(default=2000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    @field_validator('chunk_overlap')
    def overlap_must_be_less_than_size(cls, v, info):
        if 'chunk_size' in info.data and v >= info.data['chunk_size']:
            raise ValueError('chunk_overlap must be strictly less than chunk_size')
        return v

class ChildSplitterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_size: int = Field(default=400, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    @field_validator('chunk_overlap')
    def overlap_must_be_less_than_size(cls, v, info):
        if 'chunk_size' in info.data and v >= info.data['chunk_size']:
            raise ValueError('chunk_overlap must be strictly less than chunk_size')
        return v


    
class GroqConfig(BaseSettings):
    """Holds the shared API key and the separate task configurations."""
    groq_api_key: SecretStr = Field(default=SecretStr(""), alias="GROQ_API_KEY")
    
    # Synthesis (The Writer)
    synthesis_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_SYNTHESIS_MODEL")
    synthesis_temperature: float = Field(default=0.2, alias="GROQ_SYNTHESIS_TEMP")
    
    # Routing (The Traffic Cop)
    router_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_ROUTER_MODEL")
    router_temperature: float = Field(default=0.0, alias="GROQ_ROUTER_TEMP")

    condense_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_ROUTER_MODEL")
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid"
    )
  

# 3. New Advanced Retrieval Configs
class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retriever_k: int = Field(default=20, description="Initial chunks fetched by Vector DB")
    summary_k:int = Field(default=100, description="Initial chunks fetched by Vector DB")
    ensemble_weights: list[float] = Field(default_factory=lambda: [0.5, 0.5])

class RerankerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_name: str = "BAAI/bge-reranker-base"
    top_n: int = Field(default=3, description="Final chunks passed to LLM")

# 4. The Master Settings Object
class AppSettings(BaseModel):
    """Master configuration object passed into the AppContainer."""
    model_config = ConfigDict(extra="forbid")
    
    db: DatabaseConfig = Field(default_factory=DatabaseConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


    parent_splitter: ParentSplitterConfig = Field(default_factory=ParentSplitterConfig)
    child_splitter: ChildSplitterConfig = Field(default_factory=ChildSplitterConfig)


    groq: GroqConfig = Field(default_factory=lambda: GroqConfig()) # type: ignore
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)