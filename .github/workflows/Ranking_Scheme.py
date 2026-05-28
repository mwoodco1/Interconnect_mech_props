import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('Ranking_data.csv', header=None)

df.index = [
    "Young's Modulus",
    'Density',
    'Pugh Ratio',
    'Cost',
    'Label'
]

df = df.iloc[:, 1:]


### Extract data ###
youngs = df.loc["Young's Modulus"].astype(float)
density = df.loc['Density'].astype(float)
pugh = df.loc["Pugh Ratio"].astype(float)
cost = df.loc["Cost"].astype(float)
labels = df.loc["Label"]

### Normalize function ###
def normalize(x):
    x = x.astype(float)
    return (x - x.min()) / (x.max() - x.min())

### Normalize properties ###
youngs_n = normalize(youngs)
pugh_n = normalize(pugh)
density_n = normalize(density)
cost_n = normalize(cost)

### Invert where "lower is better" ###
density_n = 1 - density_n
cost_n = 1 - cost_n

### Collect properties ###
X = np.vstack([youngs_n, pugh_n, density_n, cost_n]).T
n_materials = X.shape[0]

### Dirichlet sampling ###
n_samples = 10000
W = np.random.dirichlet(alpha=[1, 1, 1, 1], size=n_samples)

### Softmax/Beta parameter ###
beta = 10

### Robustness accumulator ###
R = np.zeros(n_materials)

### Preference loop ###
for w in W:

    scores = X @ w

    
    scores = scores - np.nanmax(scores)
    exp_scores = np.exp(beta * scores)

    
    if np.isfinite(exp_scores).sum() == 0:
        continue

    prob = exp_scores / exp_scores.sum()

    R += prob

### Normalize Values ###
R /= n_samples

### Make it a Series ###
robustness = pd.Series(R, index=df.columns)

### Group by Label ###

grouped = robustness.groupby(labels).sum()

grouped = grouped.sort_values(ascending=False)

### Plotting ###

def make_bar_plot(values, title):

    plt.figure(figsize=(10, 5))

    x = np.arange(len(values.index))

    plt.bar(x, values.values)

    for i, v in enumerate(values.values):
        plt.text(
            x[i],
            v + 0.005,
            f'{v:.4f}',
            ha='center',
            va='bottom',
            fontsize=18
        )

    ax = plt.gca()
    
    for spine in ax.spines.values():
        spine.set_linewidth(3)

    plt.ylim(0, 0.4)

    plt.ylabel("Expected Selection Probability", fontsize=22)

    plt.xticks(
        x,
        values.index,
        rotation=0,
        ha='center'
    )

    plt.tick_params(
        axis='both',
        which='major',
        labelsize=20
    )

    plt.tight_layout()

    plt.savefig(
        "Material_Robustness.png",
        dpi=600,
        bbox_inches='tight'
    )

    plt.savefig(
        "Material_Robustness.pdf",
        bbox_inches='tight'
    )

    plt.show()

make_bar_plot(
    grouped,
    "Material Robustness"
)