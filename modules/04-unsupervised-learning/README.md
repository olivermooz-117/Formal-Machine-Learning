# Module 04: Unsupervised learning

## Learning outcomes
- Implement k-means
- Reduce dimensions with PCA
- Judge clusters without labels

## K-means
Alternate between assigning each point to its nearest centre and moving each
centre to the mean of its points. Results depend on the starting centres.

## PCA
Centre the data, then take its singular value decomposition. The leading
right singular vectors are the directions of greatest variance.

## Silhouette score
Compares each point's distance within its cluster and to the next nearest
cluster. It ranges from -1 to 1; higher is better.

## Run
    python3 modules/04-unsupervised-learning/experiment.py
