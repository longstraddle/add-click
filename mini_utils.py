from IPython.core.display import display, HTML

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