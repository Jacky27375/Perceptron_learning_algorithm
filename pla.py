import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def load_data(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, filename)
    if not os.path.exists(file_path):
        file_path = filename
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Could not find {filename}")
        
    df = pd.read_csv(file_path)
    X = df.iloc[:, 0:2].values
    y = df.iloc[:, 2].values
    y = np.where(y == 0, -1, 1)
    
    return X, y

class PLA:
    def __init__(self, max_iter=100):
        self.max_iter = max_iter
        self.w = None
        # self.opt_w = None
        # self.opt_idx = 0
        self.errors_history = []
        self.bias = 0
        # self.opt_bias = 0

    def fit(self, X, y):
        n_features = X.shape[1]
        self.w = np.zeros(n_features)
        self.opt_w = np.zeros(n_features)
        self.errors_history = []
        self.bias = 0
        self.opt_bias = 0
        
        for i in range(self.max_iter):
            errors = 0
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.w) + self.bias

                y_pred = 1 if linear_output >= 0 else -1
                
                if y[idx] != y_pred:
                    self.w += y[idx] * x_i
                    self.bias += y[idx]
                    errors += 1
                    
            # if errors <= self.errors_history[self.opt_idx] if self.errors_history else float('inf'):
            #     self.opt_w = self.w.copy()
            #     self.opt_bias = self.bias
            #     self.opt_idx = i
            
            self.errors_history.append(errors)

            if errors == 0:
                break
            
def plot_error(errors_history, title):
    plt.figure()
    plt.plot(range(1, len(errors_history) + 1), errors_history)
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Number of misclassified points')
    plt.grid()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, title.replace(" ", "_") + '.png')
    plt.savefig(file_path)
    plt.show()
    
def plot_boundary(X, y, pla, title):
    plt.figure()
    
    plt.scatter(X[y == -1][:, 0], X[y == -1][:, 1], color='red', marker='o', label='Class 0')
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], color='blue', marker='x', label='Class 1')
  
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    
    # if pla.opt_w[1] != 0:
    #     x_values = np.array([x_min, x_max])
    #     y_values = -(pla.opt_w[0] * x_values + pla.opt_bias) / pla.opt_w[1]
    #     plt.plot(x_values, y_values, linestyle='--', label='Decision Boundary')
    # elif pla.opt_w[0] != 0:
    #     plt.axvline(x=-pla.opt_bias/pla.opt_w[0], linestyle='--', label='Decision Boundary')
    
    if pla.w[1] != 0:
        x_values = np.array([x_min, x_max])
        y_values = -(pla.w[0] * x_values + pla.bias) / pla.w[1]
        plt.plot(x_values, y_values, linestyle='--', label='Decision Boundary')
    elif pla.w[0] != 0:
        plt.axvline(x=-pla.bias/pla.w[0], linestyle='--', label='Decision Boundary')
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, title.replace(" ", "_") + '.png')
    plt.savefig(file_path)
    plt.show()

if __name__ == "__main__":
    datasets = ["linearly_separable_data.csv", "linearly_inseparable_data.csv"]

    for dataset in datasets:
        try:
            X, y = load_data(dataset)
            iter = 100
            pla = PLA(max_iter=iter)
            pla.fit(X, y)
            
            print(f"Dataset: {dataset}")
            print(f"Weights: {pla.w}, Bias: {pla.bias}")
            # print(f"Optimal Weights: {pla.opt_w}, Optimal Bias: {pla.opt_bias}")
            print(f"Number of iterations: {len(pla.errors_history)}")
            print(f"Final number of misclassified points: {pla.errors_history[-1]}")
            # print(f"Optimal iteration: {pla.opt_idx + 1} with {pla.errors_history[pla.opt_idx]} misclassified points")
            
            plot_error(pla.errors_history, f'{dataset.replace(".csv", "")}:Training Error vs Iterations')
            plot_boundary(X, y, pla, f'{dataset.replace(".csv", "")}:Decision Boundary')
            
            
            print("\n")
            
        except Exception as e:
            print(f"Error loading {dataset}: {e}")
            continue
