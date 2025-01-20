from IPython.core.display import display, HTML
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def display_tensorboard():
    display(HTML('''
    <div style="position: relative; padding: 10px; background-color: #f5f5f5; border-radius: 5px;">
        <pre id="code-block-tensorboard" style="margin: 0; white-space: pre-wrap;">tensorboard --bind_all --logdir /home/dsrg/ad_click_marcel_friedrich/tensorboard-logs &</pre>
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

def confusion_matrix_plot(y_true, y_pred, figsize=(10, 6), cmap="Blues", cbar=False, lw=5):
    """
    Plots a confusion matrix heatmap with annotated values and highlights 
    the diagonal (true positives and true negatives) in lime green and 
    off-diagonal elements (errors) in red.

    Parameters
    ----------
    y_true : array-like
        Ground truth (true labels) of the binary classification problem.
    y_pred : array-like
        Predicted labels from the classification model.
    figsize : tuple, optional, default=(10, 6)
        The size of the figure for the heatmap plot.
    cmap : str, optional, default="Blues"
        The colormap to use for the heatmap.
    cbar : bool, optional, default=False
        Whether to display a color bar for the heatmap.
    lw : float, optional, default=5
        Line width for the rectangle highlights.

    Returns
    -------
    None
        The function displays the confusion matrix plot.

    Raises
    ------
    ValueError
        If `y_true` and `y_pred` have mismatched lengths.

    Examples
    --------
    >>> from sklearn.metrics import confusion_matrix
    >>> y_true = [0, 1, 0, 1, 1, 0, 1]
    >>> y_pred = [0, 1, 0, 0, 1, 1, 1]
    >>> confusion_matrix_plot(y_true, y_pred)
    """
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n>>>Accuracy: {((cm[0][0] + cm[1][1]) / len(y_pred))*100:.2f}%\n")
    
    plt.figure(figsize=figsize) 
    ax = sns.heatmap(data=cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicted Negative', 'Predicted Positive'], yticklabels=['Actual Negative', 'Actual Positive'], cbar=cbar, linewidths=lw)

    for i in range(cm.shape[0]): 
        for j in range(cm.shape[1]): 
            if i == j: 
                ax.add_patch(plt.Rectangle((j, i), width=0.985, height=0.985, fill=False, edgecolor='lime', lw=lw)) 
            else: 
                ax.add_patch(plt.Rectangle((j, i), width=0.985, height=0.985, fill=False, edgecolor='red', lw=lw))
        
    plt.xlabel('Predicted') 
    plt.ylabel('Actual') 
    plt.title('Confusion Matrix') 
    plt.show()