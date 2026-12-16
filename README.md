<p align="center"><img src="docs/banner.svg" alt="Graph-based kNN for web document classification" width="100%"></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="NetworkX" src="https://img.shields.io/badge/NetworkX-graphs-0B1220?style=flat-square">
  <img alt="BeautifulSoup" src="https://img.shields.io/badge/BeautifulSoup-scraping-0B1220?style=flat-square">
  <img alt="NLTK" src="https://img.shields.io/badge/NLTK-154F5B?style=flat-square">
  <img alt="Course project" src="https://img.shields.io/badge/type-course%20project-A78BFA?style=flat-square">
</p>

Classifies web pages by turning each document into a graph and finding its nearest training documents under a graph distance, instead of comparing word-count vectors. Three topics: Lifestyle and Hobbies, Disease and Symptoms, Travel.

<table>
<tr>
<td width="50%" valign="top">

### Result

7 of 9 test documents classified correctly (about 78%) in 0.85 seconds. The two misses, `D4_LH_T` and `D6_LH_T`, were both predicted as Travel.

Nine test files is a small sample, so read this as a demonstration of the method and not a benchmark.

</td>
<td width="50%" valign="top">

<img src="docs/results.png" alt="Predicted against actual class for the nine test files" width="100%">

</td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    A[Web page] --> B[Scrape paragraphs<br/>BeautifulSoup]
    B --> C[Clean: stop words,<br/>lemmas, 550 words]
    C --> D[Text to graph<br/>words = nodes,<br/>neighbours = edges]
    D --> E[Distance to each<br/>training graph]
    E --> F[5 nearest<br/>vote]
    F --> G[Class c1 / c2 / c3]
```

Every distinct word becomes a node, and an edge joins each pair of words that appear next to each other. The distance between two documents is `1 - |mcs| / max(size(G1), size(G2))`, where size is nodes plus edges.

<details>
<summary>About the distance, data and files</summary>

<br>

- The maximum common subgraph is approximated by the number of shared nodes plus shared edges (set intersections). That is cheap, but it is not an exact maximum common subgraph.
- The class comes from the file name: `LH` is `c1` (Lifestyle and Hobbies), `DS` is `c2` (Disease and Symptoms), `TR` is `c3` (Travel).
- `Data/Training_files` has 36 documents and `Data/Testing_files` has 9.
- `Source code/Scrapping_and_Processing.py` preprocesses one URL (edit it in `main()`): paragraph text, stop words dropped, truncated to 550 words, lowercased, lemmatised, tokens under three characters removed. It prints the cleaned text and word count.
- `Source code/Implementation.py` does the classification and prints the predicted-against-actual table.

</details>

## Run it

```bash
pip install networkx requests beautifulsoup4 nltk
python "Source code/Implementation.py"
```

`Implementation.py` has the Windows paths of the original machine hard-coded for the two data folders (`test_directory` and `train_directory`, near line 76). Change them to your local `Data/Testing_files` and `Data/Training_files` before running.

## Contributors

- Messam Naqvi
