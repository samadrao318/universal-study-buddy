"""
Configuration module for Azure OpenAI and environment setup.
Yahan sab Azure settings load hongi aur validate hongi.
"""

import os
from typing import Tuple
from dotenv import load_dotenv
from pydantic import BaseModel, Field


# Load .env file
load_dotenv()


class AzureConfig(BaseModel):
    """Azure OpenAI Configuration Model"""
    api_key: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    api_version: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"))
    llm_deployment: str = Field(default_factory=lambda: os.getenv("AZURE_DEPLOYMENT_NAME", ""))
    embedding_deployment: str = Field(default_factory=lambda: os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME", ""))

    class Config:
        """Pydantic config"""
        arbitrary_types_allowed = True

    def validate(self) -> Tuple[bool, str]:
        """
        Azure config validate karo.
        Returns: (is_valid, message)
        """
        required_fields = {
            "api_key": self.api_key,
            "endpoint": self.endpoint,
            "llm_deployment": self.llm_deployment,
            "embedding_deployment": self.embedding_deployment,
        }
        
        missing = [k for k, v in required_fields.items() if not v]
        
        if missing:
            return False, f"Missing env vars: {', '.join(missing)}"
        
        if not self.endpoint.startswith("https://"):
            return False, "Invalid endpoint URL format"
        
        return True, "✅ Azure Configuration Valid"


# Global config instance
azure_config = AzureConfig()


def get_azure_config() -> AzureConfig:
    """Get Azure configuration instance"""
    return azure_config


def validate_azure_config() -> Tuple[bool, str]:
    """Validate and return config status"""
    return azure_config.validate()