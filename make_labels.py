'''
    python make_labels.py

'''


import os
import pandas as pd
import numpy as np


data = pd.read_excel('./TrainingPrints.xlsx',
                     sheet_name='Single Line Measurements')
print(data.head())

data.to_csv('./TrainingPrints.csv')

data = pd.read_csv('./TrainingPrints.csv')
print(data.head())

df1 = data[['Image #1', 
            #'Width 1 G/B', 
            #'Smoothness 1 G/B (1/0)', 
            #'Sputter 1',
            'Over-deposition 1'
            ]]
df1.rename(columns={'Image #1': 'Image', 
                    #'Width 1 G/B': 'Width',
                    #'Smoothness 1 G/B (1/0)': 'Smoothness', 
                    #'Sputter 1': 'Sputter',
                    'Over-deposition 1': 'Over-deposition'
                    }, 
           inplace=True)
print(df1.head())

df2 = data[['Image #2', 
            #'Width 2 G/B', 
            #'Smoothness 2 G/B (1/0)', 
            #'Sputter 2',
            'Over-deposition 2'
            ]]
df2.rename(columns={'Image #2': 'Image', 
                    #'Width 2 G/B': 'Width',
                    #'Smoothness 2 G/B (1/0)': 'Smoothness', 
                    #'Sputter 2': 'Sputter',
                    'Over-deposition 2': 'Over-deposition'
                    }, 
           inplace=True)
print(df2.head())

df3 = data[['Image #3', 
            #'Width 3 G/B', 
            #'Smoothness 3 G/B (1/0)', 
            #'Sputter 3',
            'Over-deposition 3'
            ]]
df3.rename(columns={'Image #3': 'Image', 
                    #'Width 3 G/B': 'Width',
                    #'Smoothness 3 G/B (1/0)': 'Smoothness', 
                    #'Sputter 3': 'Sputter',
                    'Over-deposition 3': 'Over-deposition'
                    }, 
           inplace=True)
print(df3.head())

df = pd.concat([df1, df2, df3], axis=0)
print(df.head())
df.to_csv("Images_OverDep.csv")
