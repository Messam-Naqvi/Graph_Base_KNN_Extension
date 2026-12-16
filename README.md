# Web Document Classification using Graph-Based Model

This project implements a document classification system using a graph-based extension of the k-Nearest Neighbors (kNN) algorithm. Instead of turning each document into a vector, each document becomes a graph, and a test document is classified by looking at its nearest training documents under a graph distance.

## How it works

`Source code/Implementation.py` does the classification:

1. **Text to graph.** Every distinct word is a node, and an edge joins each pair of words that are adjacent in the text.
2. **Distance.** The distance between two documents is `1 - |mcs| / max(size(G1), size(G2))`, where the size of a graph is its node count plus its edge count. The "maximum common subgraph" is approximated by the number of shared nodes plus shared edges (set intersections). That is cheap, but it is not an exact maximum common subgraph.
3. **kNN.** For each test file, the 5 training files with the smallest distance vote, and the majority class is the prediction. The class comes from the file name: `LH` is `c1` (Lifestyle and Hobbies), `DS` is `c2` (Disease and Symptoms), `TR` is `c3` (Travel).
4. The script prints a table of predicted against actual classes for the 9 test files, and the running time.

`Source code/Scrapping_and_Processing.py` is the preprocessing step. For one URL it pulls the paragraph text with `requests` and BeautifulSoup, drops stop words and truncates to 550 words, lowercases, strips punctuation, lemmatises with NLTK and discards tokens shorter than three characters. It prints the cleaned text and word count.

## Data

The `Data` folder holds the documents:

- `Data/Training_files`: 36 files
- `Data/Testing_files`: 9 files

## Result

![Predicted against actual classes on the 9 test files](image.png)

The saved run classifies 7 of the 9 test documents correctly (about 78%) in 0.85 seconds. The two misses, `D4_LH_T` and `D6_LH_T`, were both predicted as Travel. With only 9 test files this is a small sample, so treat it as a demonstration of the method and not a benchmark.

## Running it

```
pip install networkx requests beautifulsoup4 nltk
python "Source code/Scrapping_and_Processing.py"   # optional, preprocesses one page (edit the URL in main())
python "Source code/Implementation.py"
```

`Implementation.py` has the Windows paths of the original machine hard-coded for the two data folders (`test_directory` and `train_directory`, near line 76). Change them to your local `Data/Testing_files` and `Data/Training_files` before running. The project was written for Python 3.

## Contributors

- Messam Naqvi
