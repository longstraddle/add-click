from IPython.core.display import display, HTML
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


def display_tensorboard(subdirectory=""):
    """
    Display a button to copy the command to the clipboard to launch TensorBoard with a specified log directory.

    Parameters:
    subdirectory (str): The subdirectory to insert between the project directory 
                        and the 'tensorboard-logs' directory for TensorBoard. 
                        Defaults to an empty string, meaning no intermediate subdirectory is added.

    Example:
    >>> display_tensorboard('dnn_class_weights_100')
    tensorboard --bind_all --logdir /home/dsrg/ad_click_marcel_friedrich/dnn_class_weights_100/tensorboard-logs &

    """
    base_logdir = "/home/dsrg/ad_click_marcel_friedrich"
    logdir = f"{base_logdir}/{subdirectory}/tensorboard-logs" if subdirectory else f"{base_logdir}/tensorboard-logs"
    
    display(HTML(f'''
    <div style="position: relative; padding: 10px; background-color: #f5f5f5; border-radius: 5px;">
        <pre id="code-block-tensorboard" style="margin: 0; white-space: pre-wrap;">tensorboard --bind_all --logdir {logdir} &</pre>
        <button id="button-tensorboard" onclick="copyToClipboard('code-block-tensorboard', 'button-tensorboard')" 
            style="
                margin-top: 10px; 
                padding: 5px 15px; 
                cursor: pointer; 
                border: none; 
                background-color: #007bff; 
                color: white; 
                border-radius: 5px; 
                font-size: 14px;
                text-align: left;"
            onmouseover="this.style.backgroundColor='#0056b3'"
            onmouseout="this.style.backgroundColor='#007bff'">
            Copy
        </button>
    </div>

    <script>
    function copyToClipboard(blockId, buttonId) {{
        const codeBlock = document.getElementById(blockId).textContent.trim();
        navigator.clipboard.writeText(codeBlock).then(() => {{
            const button = document.getElementById(buttonId);
            button.style.backgroundColor = '#28a745'; // Green color for success
            button.textContent = 'Copied!';
            setTimeout(() => {{
                button.style.backgroundColor = '#007bff'; // Reset to original
                button.textContent = 'Copy';
            }}, 2000); // Revert after 2 seconds
        }}).catch(err => {{
            console.error("Error copying text: ", err);
        }});
    }}
    </script>
    '''))

def display_gpustat():
    display(HTML('''
    <div style="position: relative; padding: 10px; background-color: #f5f5f5; border-radius: 5px;">
        <pre id="code-block-gpustat" style="margin: 0; white-space: pre-wrap;">gpustat -cp</pre>
        <button id="button-gpustat" onclick="copyToClipboard('code-block-gpustat', 'button-gpustat')" 
            style="
                margin-top: 10px; 
                padding: 5px 15px; 
                cursor: pointer; 
                border: none; 
                background-color: #007bff; 
                color: white; 
                border-radius: 5px; 
                font-size: 14px;
                text-align: left;"
            onmouseover="this.style.backgroundColor='#0056b3'"
            onmouseout="this.style.backgroundColor='#007bff'">
            Copy
        </button>
    </div>

    <script>
    function copyToClipboard(blockId, buttonId) {
        const codeBlock = document.getElementById(blockId).textContent.trim();
        navigator.clipboard.writeText(codeBlock).then(() => {
            const button = document.getElementById(buttonId);
            button.style.backgroundColor = '#28a745'; // Green color for success
            button.textContent = 'Copied!';
            setTimeout(() => {
                button.style.backgroundColor = '#007bff'; // Reset to original
                button.textContent = 'Copy';
            }, 2000); // Revert after 2 seconds
        }).catch(err => {
            console.error("Error copying text: ", err);
        });
    }
    </script>
    '''))


def display_nvidia_smi():
    display(HTML('''
    <div style="position: relative; padding: 10px; background-color: #f5f5f5; border-radius: 5px;">
        <pre id="code-block-nvidia-smi" style="margin: 0; white-space: pre-wrap;">nvidia-smi</pre>
        <button id="button-nvidia-smi" onclick="copyToClipboard('code-block-nvidia-smi', 'button-nvidia-smi')" 
            style="
                margin-top: 10px; 
                padding: 5px 15px; 
                cursor: pointer; 
                border: none; 
                background-color: #007bff; 
                color: white; 
                border-radius: 5px; 
                font-size: 14px;
                text-align: left;"
            onmouseover="this.style.backgroundColor='#0056b3'"
            onmouseout="this.style.backgroundColor='#007bff'">
            Copy
        </button>
    </div>

    <script>
    function copyToClipboard(blockId, buttonId) {
        const codeBlock = document.getElementById(blockId).textContent.trim();
        navigator.clipboard.writeText(codeBlock).then(() => {
            const button = document.getElementById(buttonId);
            button.style.backgroundColor = '#28a745'; // Green color for success
            button.textContent = 'Copied!';
            setTimeout(() => {
                button.style.backgroundColor = '#007bff'; // Reset to original
                button.textContent = 'Copy';
            }, 2000); // Revert after 2 seconds
        }).catch(err => {
            console.error("Error copying text: ", err);
        });
    }
    </script>
    '''))


def confusion_matrix_plot(y_true, y_pred, figsize=(8, 6), cmap="Blues"):
    """
    Plots a simple confusion matrix heatmap and outputs classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground truth (true labels) of the binary classification problem.
    y_pred : array-like
        Predicted labels from the classification model.
    figsize : tuple, optional, default=(8, 6)
        The size of the figure for the heatmap plot.
    cmap : str, optional, default="Blues"
        The colormap to use for the heatmap.

    Returns
    -------
    None
        The function displays the confusion matrix plot and prints classification metrics.
    """
    # Berechnung der Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    # Metriken berechnen
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = (cm[0][0] + cm[1][1]) / cm.sum()

    # Metriken ausgeben
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}\n")

    # Plot der Confusion Matrix
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=["Predicted: 0", "Predicted: 1"],
        yticklabels=["Actual: 0", "Actual: 1"],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.xlabel("Predicted Labels", fontsize=12)
    plt.ylabel("Actual Labels", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14)
    plt.tight_layout()
    plt.show()