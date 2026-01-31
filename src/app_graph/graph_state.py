
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Literal
from pydantic import Field

class ValidationStep(TypedDict):
    step_name: Literal["INJECTION_DETECTION", "SAFETY_TAXONOMY", "RELEVANCE_CHECK"] = Field(description="The name of the validation step.")
    passed: bool = Field(description="Indicates whether the input passed this validation step.")
    details: str = Field(description="Additional details about the validation step result.")

class WFGraphState(TypedDict):
    messages: Annotated[list, add_messages]
    validation_steps: Annotated[list[ValidationStep], Field(description="List of validation steps and their results.")]
    

