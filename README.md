# Legal document retrieval and question answering

A hackathon prototype for searching legal documents and generating responses grounded in retrieved material. It combines a Streamlit interface, FAISS similarity search and metadata-aware filtering.

## Implementation

| Component | Purpose |
| --- | --- |
| [Training/training.ipynb](Training/training.ipynb) | Index preparation experiments |
| [Inference/Chatbot.py](Inference/Chatbot.py) | Conversation interface, retrieval and response streaming |
| [Inference/self_query_retriever.py](Inference/self_query_retriever.py) | Metadata comparisons and recursive Boolean filters |
| [Inference/utils.py](Inference/utils.py) | Vector-store and retrieval utilities |
| [Inference/prompts.json](Inference/prompts.json) | Prompt configuration |

The retrieval tests exercise numerical comparisons, Boolean intersections and unions, membership and keyword caching.

```bash
python -m unittest discover -s tests -v
```

## Application environment

The original application uses the dependencies in [Inference/requirements.txt](Inference/requirements.txt) and configuration in [Inference/config.py](Inference/config.py). Full execution requires an authorised document index and the appropriate service configuration. The offline tests do not require API credentials.

The complete chatbot, cloud storage integration and response quality have not been validated end to end. Do not load untrusted serialized indexes or distribute private legal records. See [artifact hygiene](docs/artifact-hygiene.md) for index handling.
