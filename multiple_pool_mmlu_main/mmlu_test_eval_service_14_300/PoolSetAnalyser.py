import os
import sys
sys.path.append(
    f"{os.path.dirname(os.path.abspath(__file__))}/../.."
)

import numpy as np
import pandas as pd
import glob
from data.dataset.config import SERVICE_SETS

class PoolSetAnalyser:
    def __init__(self, specialists):
        self.specialists = specialists      
        self.sets = {}                      
        self.data = {}                      

    def read_csv(self, file):
        self.data[file] = pd.read_csv(file)


    def make_sets(self, group_size, seed=2026):
        random_generator = np.random.default_rng(seed)
        self.sets = {}
        for set_number in range(1, 6):             # 5 groups
            shuffled = random_generator.permutation(self.specialists)
            first_ones = shuffled[:group_size]
            label = "K=" + str(group_size) + " set " + str(set_number)
            self.sets[label] = [str(name) for name in first_ones]

        for label in self.sets:
            print(label, self.sets[label])


    



if __name__ == "__main__":
    specialists = SERVICE_SETS[14]
    
    files = glob.glob("bi-encoder_*.csv") + glob.glob("colbert_*.csv") + glob.glob("cross-encoder_*.csv")

    analyser = PoolSetAnalyser(specialists)
    for file in files:
        analyser.read_csv(file)
    print(len(analyser.data), "files loaded")

    analyser.make_sets(group_size=3)