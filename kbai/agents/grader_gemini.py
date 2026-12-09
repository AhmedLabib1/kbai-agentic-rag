
"""Gemini adapter for single and batch evidence grading."""

from google import genai
from google.genai import types

from .grader import ModelCompletion


# ==========================================
# Single Grading Response Schema
# ==========================================

SINGLE_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "supporting_chunk_ids": {
            "type": "ARRAY",
            "items": {
                "type": "STRING"
            }
        }
    },
    "required": [
        "supporting_chunk_ids"
    ]
}


# ==========================================
# Batch Grading Response Schema
# ==========================================

BATCH_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "coverage": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question_id": {
                        "type": "STRING"
                    },
                    "supporting_chunk_ids": {
                        "type": "ARRAY",
                        "items": {
                            "type": "STRING"
                        }
                    }
                },
                "required": [
                    "question_id",
                    "supporting_chunk_ids"
                ]
            }
        }
    },
    "required": [
        "coverage"
    ]
}


# ==========================================
# Gemini Completion Factory
# ==========================================

def make_gemini_completion(
    client: genai.Client,
    model_name: str,
    *,
    batch: bool = False
) -> ModelCompletion:

    response_schema = (
        BATCH_RESPONSE_SCHEMA
        if batch
        else SINGLE_RESPONSE_SCHEMA
    )

    def completion(
        system_prompt: str,
        user_prompt: str
    ) -> str:

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,

                thinking_config=types.ThinkingConfig(
                    thinking_level="LOW"
                ),

                max_output_tokens=2048,

                response_mime_type="application/json",
                response_schema=response_schema
            )
        )

        if not response.text or not response.text.strip():
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return response.text

    return completion
