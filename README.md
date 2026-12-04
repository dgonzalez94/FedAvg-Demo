# Federated Averaging (FedAvg) Simulation

## Overview

This project implements a Federated Averaging (FedAvg) simulation using Python and NumPy. It shows how multiple clients can collaboratively train a machine learning model without sharing their local datasets with the central server.

The simulation compares federated learning against centralized training using logistic regression on synthetically generated binary classification data.

## Features

- Synthetic binary classification dataset generation
- Non-IID data partitioning across 10 clients
- Local client training using mini-batch gradient descent
- Federated Averaging with weighted model aggregation
- Binary cross-entropy loss and accuracy evaluation
- Visualization of client data distributions and training performance
- Comparison between federated and centralized training

## Requirements

- Python 3
- NumPy
- Matplotlib

## Installation

link to the official [Python installation page](https://www.python.org/downloads/)

Install the required Python libraries using pip:

```bash
pip install numpy matplotlib
```

## Usage

Run the Python script:

```bash
python fedavg.py
```

The program will:

1. Generate a synthetic binary classification dataset.
2. Divide the training data among 10 clients using a non-IID distribution.
3. Display the distribution of class labels across clients.
4. Train a logistic regression model using Federated Averaging.
5. Train a centralized baseline model.
6. Display and compare the final test accuracies.
7. Plot model accuracy and loss across communication rounds.

## Output

The program produces:

- Client class distribution visualization
- Test accuracy and loss throughout training
- Final FedAvg test accuracy
- Final centralized test accuracy
- Accuracy and loss comparison plots

## Implementation

### Data Generation

Synthetic features and binary labels are generated using a randomly initialized weight vector. This provides a controlled dataset for evaluating the learning algorithms.

### Non-IID Client Distribution

The training data is sorted by class label and divided into slices. Each client receives two randomly selected slices, resulting in intentionally uneven class distributions.

### Federated Averaging

Clients perform local model training using mini-batch gradient descent. The server aggregates their resulting model weights using a weighted average based on the number of training samples held by each selected client.

### Centralized Baseline

A centralized logistic regression model is trained on the complete training dataset. Its performance is compared against the federated model to examine differences in accuracy.

## Output

The program produces:

- Client class distribution visualization
- Test accuracy and loss throughout training
- Final FedAvg test accuracy
- Final centralized test accuracy
- Accuracy and loss comparison plots

## Limitations

- Uses synthetic rather than real-world data.
- Implements logistic regression rather than a neural network.
- Simulates clients locally instead of using distributed devices.
- Does not implement communication security or privacy mechanisms such as differential privacy or secure aggregation.
- Results depend on the chosen training parameters and data partitioning.

## Authors

Daniel Gonzalez,  Gray Roberts,  Kyle Kumer,  John French, Noah Sims
