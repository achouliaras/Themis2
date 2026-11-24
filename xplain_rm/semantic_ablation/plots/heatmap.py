"""Grid heatmap of a position sweep next to its reference scene (plots the output of
`scenarios.position_heatmap.run_position_ablation`). Takes an already-rendered frame array; it
never touches the env or the models itself."""
import matplotlib.pyplot as plt


def plot_ablation_heatmap(heatmap, frame, title, cmap='RdYlGn'):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(frame)
    axes[0].set_title("Scene (reference)", fontsize=9)
    axes[0].axis('off')
    im = axes[1].imshow(heatmap, cmap=cmap)
    axes[1].set_title(title, fontsize=9)
    axes[1].axis('off')
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()
