from .pgvector import PG_VectorStore
from .openai.openai_chat import OpenAI_Chat


class LocalContext_OpenAI(PG_VectorStore, OpenAI_Chat):
    def __init__(self, config=None):
        PG_VectorStore.__init__(self, config=config)
        OpenAI_Chat.__init__(self, config=config)
