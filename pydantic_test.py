from pydantic import BaseModel
from typing import Literal


class IntentResult(BaseModel):
    intent: Literal["TRANSLATION", "DOCUMENT", "GENERAL"]
    reason: str

result = IntentResult(
    intent="DOCUMENT",
    reason="The user is asking about information in the uploaded document."
)

print(result)
print("Intent: ",result.intent)
print("Reason: ",result.reason)