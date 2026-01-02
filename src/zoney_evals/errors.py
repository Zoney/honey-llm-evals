"""Custom exception classes with helpful error messages."""

import os


class MissingEnvVarError(Exception):
    """Raised when a required environment variable is missing."""

    def __init__(self, var_name: str, description: str, example_value: str | None = None):
        self.var_name = var_name
        self.description = description
        self.example_value = example_value
        message = (
            f"{var_name} is required for {description}. "
            f"Set it with: export {var_name}=your_value or add it to .env file"
        )
        if example_value:
            message += f"\nExample: export {var_name}={example_value}"
        super().__init__(message)


class ModelAuthError(Exception):
    """Raised when model access fails due to authentication."""

    def __init__(
        self,
        model_id: str,
        message: str,
        model_url: str | None = None,
        requires_license: bool = False,
    ):
        self.model_id = model_id
        self.model_url = model_url
        self.requires_license = requires_license
        full_message = message
        if model_url:
            full_message += f"\nVisit {model_url} to accept the license and get your token."
        if requires_license:
            full_message += (
                "\nThis model requires you to accept the license on Hugging Face. "
                "After accepting, set your token with: export HF_TOKEN=your_token_here"
            )
        super().__init__(full_message)


class ConfigurationError(Exception):
    """Raised for invalid configurations."""

    pass


def check_env_var(var_name: str, description: str, example_value: str | None = None) -> str:
    """
    Check if an environment variable is set.

    Args:
        var_name: Name of the environment variable
        description: What the variable is used for
        example_value: Optional example value to show in error message

    Returns:
        The value of the environment variable

    Raises:
        MissingEnvVarError: If the variable is not set
    """
    value = os.getenv(var_name)
    if value is None:
        raise MissingEnvVarError(var_name, description, example_value)
    return value
