# TopoRAG

[![PyPI version](https://badge.fury.io/py/toporag.svg)](https://pypi.org/project/toporag/0.1.0/)

TopoRAG is a Topological Data Analysis (TDA) library designed to detect conceptual gaps and blind spots in text documents, specifically useful for evaluating the context retrieved in Retrieval-Augmented Generation (RAG) pipelines.

By using Persistent Homology (via Ripser), it identifies topological "holes" in the semantic embedding space of your text, and then uses an LLM to label those missing concepts.

## Installation

```bash
pip install toporag
```

*(Note: Currently in development, install from source)*
```bash
git clone <repository>
cd toporag_lib
pip install -e .
```

## Setup

You need an OpenAI API key for text embeddings (`text-embedding-3-small`) and gap labeling (`gpt-4o-mini`). 

```bash
export OPENAI_API_KEY="sk-..."
```

## Basic Usage

```python
import asyncio
from toporag import TopoAnalyzer

async def main():
    analyzer = TopoAnalyzer() # Automatically picks up OPENAI_API_KEY
    
    texto = """
    We started the project with great enthusiasm. The team was assembled, 
    requirements were gathered, and we had a solid plan for the architecture.
    
    Finally, we deployed the application to production and celebrated our success. 
    The customers loved the final result and our metrics improved dramatically.
    """
    
    gaps = await analyzer.analyze_text(texto)
    for gap in gaps:
        print(f"Missing Topic: {gap['topic_label']}")
        print(f"Explanation: {gap['explanation']}")
        print("---")

if __name__ == "__main__":
    asyncio.run(main())
```

## API

### `TopoAnalyzer.analyze_text(text: str, threshold: float = 0.15, max_holes: int = 5, generate_suggestions: bool = True)`
Splits the text into segments, embeds them, finds gaps with persistence above `threshold`, and uses the LLM to label up to `max_holes` gaps.

### `TopoAnalyzer.analyze_url(url: str, ...)`
Scrapes the URL for readable text and runs the topological analysis.

### `TopoAnalyzer.analyze_segments(segments: List[str], ...)`
Runs the analysis directly on a pre-chunked list of strings.

---

## 🏗️ Architecture

TopoRAG operates in 4 steps:
1. **Chunking**: Input text is split into semantic segments.
2. **Embedding**: Segments are embedded using `text-embedding-3-small`.
3. **Topological Data Analysis (TDA)**: We use **Ripser** to compute the Persistent Homology (H1 holes) of the embedding space. If the dataset is too small, we gracefully fall back to a Local Outlier Factor (LOF) approach to find sparse regions.
4. **Labeling**: The geometric "holes" are passed to `gpt-4o-mini` along with the nearest-neighbor text segments to generate a human-readable explanation of what is missing.

## 🤝 Contributing

We welcome contributions! Whether it's adding support for new embedding models (like open-source HuggingFace models), improving the TDA fallback heuristics, or fixing bugs.

**To contribute:**
1. Fork the repository.
2. Create a new branch (`git checkout -b feature/amazing-feature`).
3. Make your changes and add tests if applicable.
4. Commit your changes (`git commit -m 'Add amazing feature'`).
5. Push to the branch (`git push origin feature/amazing-feature`).
6. Open a Pull Request!

If you find a bug or have a feature request, please [open an issue](https://github.com/MuLIAICHI/toporag_lib/issues). 

## ⚖️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details. Building enterprise tools on top of this library? Go for it!
