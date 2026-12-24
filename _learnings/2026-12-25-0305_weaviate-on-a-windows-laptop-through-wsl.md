# Embedded Weaviate does not run on Windows, but one in WSL is reachable from Windows at localhost

**Symptom.** Weaviate's embedded mode (`weaviate.connect_to_embedded()`) supports Linux and macOS only, and the RAG practical
had to run on a Windows laptop when Colab had no free GPU.

**What works** (24 Dec 2026, Weaviate 1.40.2, client 4.25.1): start the embedded instance in WSL with fixed ports and keep that
Python process alive; from Windows, `weaviate.connect_to_local(port=8079, grpc_port=50050)` connects to it. No Docker.
`llms/04_rag/12_news_search/scripts/run_weaviate.py` does the first half, `NEWS_SEARCH_WEAVIATE=local` the second.

**Numbers.** 25,797 chunks with 1,024-number vectors load in 90 s with `GOMAXPROCS=3`; on 300 chunks the top 10 was identical
to an exact search; the data takes 321 MB in WSL. ATE-2-large runs on the CPU next to it in 16-bit numbers: 0.7 s a
question with 3 threads, cosine 0.997 or better with vectors made on a GPU, and half the RAM of 32-bit numbers.

**Consequences.** A class demo with a vector database and a 560M embedder does not need Colab. Only the reranker does.
