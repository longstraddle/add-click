from IPython.core.display import display, HTML
import numpy as np
import pandas as pd 
import os 
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px                              # Interactive plots
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
# Statistical analysis
from scipy import stats                                  # General statistical functions
from scipy.stats import chi2_contingency                 # Chi-squared test for categorical data

# Machine learning preprocessing
from sklearn.preprocessing import LabelEncoder           # Encoding categorical variables

import warnings
# Suppress FutureWarnings
warnings.simplefilter(action='ignore', category=FutureWarning)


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
    Plots a confusion matrix heatmap with absolute and percentage values 
    (relative to the total sum of the confusion matrix) and outputs classification metrics.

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
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    # Calculate the confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Calculate classification metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = (cm[0][0] + cm[1][1]) / cm.sum()

    # Print classification metrics
    print(f"Accuracy:  {accuracy:.3%}")
    print(f"Precision: {precision:.3%}")
    print(f"Recall:    {recall:.3%}")
    print(f"F1-Score:  {f1:.3%}\n")

    # Calculate percentage values relative to the total sum of the confusion matrix
    total = cm.sum()
    cm_percent = cm / total * 100

    # Create a combined matrix of absolute and percentage values
    labels = np.asarray([
        [f"{int(cm[i, j])}\n({cm_percent[i, j]:.3f}%)" for j in range(cm.shape[1])]
        for i in range(cm.shape[0])
    ])

    # Plot the confusion matrix
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap=cmap,
        xticklabels=["Predicted: 0", "Predicted: 1"],
        yticklabels=["Actual: 0", "Actual: 1"],
        cbar=False,
        annot_kws={"size": 12, "weight": "bold"},
    )
    plt.xlabel("Predicted Labels", fontsize=12)
    plt.ylabel("Actual Labels", fontsize=12)
    plt.title("Confusion Matrix", fontsize=14)
    plt.tight_layout()
    plt.show()



def create_pie_chart(data, column, title='Distribution of Data', width=500, height=500, colors=['#66b3ff', '#ff9999']):
    """
    Creates and displays an interactive pie chart for the specified column in the given DataFrame.

    Parameters:
    - data: pandas DataFrame containing the data.
    - column: str, the name of the column to visualize.
    - title: str, the title of the pie chart.
    - width: int, the width of the chart.
    - height: int, the height of the chart.
    - colors: list of str, color scheme for the chart slices.
    """

    if data[column].isna().any():
        print("\033[91mWarning: The data contains NaN values!\033[0m")
    

    value_counts = data[column].value_counts()
    
    fig = px.pie(
        names=value_counts.index,
        values=value_counts,
        title=title,
        color_discrete_sequence=colors,
        hole=0.0
    )
    
    fig.update_traces(
        hoverinfo="label+percent+value",
        textinfo="percent"
    )
    
    fig.update_layout(
        width=width,
        height=height,
        title_font_size=18
    )
    
    fig.show()

def plot_discrete_label_by_binned_attribute(data, attribute_column='age', label_column='click', 
                                            bins=[0, 4, 14, 18, 21, 35, 65, float('inf')], 
                                            labels=['0-4', '4-14', '14-18', '18-21', '21-35', '35-65', '65+'], 
                                            display_mode='count', height=600, width=800, 
                                            include_missing_as_category=False):
    """
    Creates an interactive plot showing the distribution of a discrete label by binned attribute groups.
    
    Parameters:
    - data: pandas DataFrame containing the data.
    - attribute_column: str, the name of the column with the attribute data (e.g., age).
    - label_column: str, the name of the column indicating the label data (e.g., click).
    - bins: list, range boundaries for categorization.
    - labels: list, labels for the binned groups.
    - display_mode: str, either 'count' for absolute values or 'percentage' for percentage display.
    - height: int, the height of the graph (default is 600).
    - width: int, the width of the graph (default is 800).
    - include_missing_as_category: bool, whether to treat missing values as a separate category (default is False).
    
    Returns:
    - None. Displays the interactive plot.
    """
    
    if data[attribute_column].isna().any():
        print("\033[91mWarning: The data contains NaN values!\033[0m")
    
    # Work with a copy of the original data
    data_copy = data.copy()
    
    # Create binned attribute groups
    data_copy['binned_group'] = pd.cut(data_copy[attribute_column], bins=bins, labels=labels, right=False)
    
    if include_missing_as_category:
        # If including missing values as a category, mark NaNs as a separate category
        data_copy['binned_group'] = data_copy['binned_group'].cat.add_categories(['Missing'])
        data_copy['binned_group'] = data_copy['binned_group'].fillna('Missing')
    
    if display_mode == 'percentage':
        # Calculate percentage distribution with explicit observed parameter
        grouped_data = data_copy.groupby(['binned_group', label_column], observed=False).size().reset_index(name='count')
        total_per_group = grouped_data.groupby('binned_group', observed=False)['count'].transform('sum')
        grouped_data['percentage'] = (grouped_data['count'] / total_per_group) * 100
        
        # Interactive plot for percentages
        fig = px.bar(
            grouped_data,
            x='binned_group',
            y='percentage',
            color=label_column,
            barmode='group',
            labels={'percentage': 'Percentage (%)', 'binned_group': f'{attribute_column.capitalize()} Group'},
            title=f'Percentage Distribution of {label_column.capitalize()} by {attribute_column.capitalize()} Group'
        )
    else:
        # Interactive plot for counts
        grouped_data = data_copy.groupby(['binned_group', label_column], observed=False).size().reset_index(name='count')
        
        # Add empty bins if necessary (ensure that every bin has a value even if it's 0)
        all_bins = pd.DataFrame({'binned_group': labels + (['Missing'] if include_missing_as_category else [])})
        grouped_data = pd.merge(all_bins, grouped_data, on='binned_group', how='left').fillna(0)

        # Ensure the bins are ordered correctly
        grouped_data['binned_group'] = pd.Categorical(grouped_data['binned_group'], categories=labels + (['Missing'] if include_missing_as_category else []), ordered=True)
        
        # Interactive plot for counts
        fig = px.bar(
            grouped_data,
            x='binned_group',
            y='count',
            color=label_column,
            barmode='group',
            labels={'count': 'Count', 'binned_group': f'{attribute_column.capitalize()} Group'},
            title=f'Distribution of {label_column.capitalize()} by {attribute_column.capitalize()} Group'
        )
    
    # Set the height and width of the graph and other layout adjustments
    fig.update_layout(
        xaxis_title=f'{attribute_column.capitalize()} Group', 
        yaxis_title='Count' if display_mode == 'count' else 'Percentage (%)',
        height=height,  # Set the height of the graph
        width=width     # Set the width of the graph
    )
    
    fig.show()

def plot_discrete_label_by_nominal_attribute(data, attribute_column='category', label_column='click', 
                                             display_mode='count', height=600, width=800, 
                                             include_missing_as_category=False):
    """
    Creates an interactive plot showing the distribution of a discrete label by nominal attribute groups.
    
    Parameters:
    - data: pandas DataFrame containing the data.
    - attribute_column: str, the name of the column with the nominal (categorical) attribute data.
    - label_column: str, the name of the column indicating the label data (e.g., click).
    - display_mode: str, either 'count' for absolute values or 'percentage' for percentage display.
    - height: int, the height of the graph (default is 600).
    - width: int, the width of the graph (default is 800).
    - include_missing_as_category: bool, whether to treat missing values (NaNs) as a separate category (default is False).
    
    Returns:
    - None. Displays the interactive plot.
    """
    
    if data[attribute_column].isna().any():
        print("\033[91mWarning: The data contains NaN values!\033[0m")
    
    # Work with a copy of the original data
    data_copy = data.copy()
    
    # Handle categorical data
    data_copy[attribute_column] = data_copy[attribute_column].astype('category')
    
    if include_missing_as_category:
        # Include 'Missing' as a category for NaN values
        data_copy[attribute_column] = data_copy[attribute_column].cat.add_categories(['Missing'])
        data_copy[attribute_column] = data_copy[attribute_column].fillna('Missing')
    
    if display_mode == 'percentage':
        # Calculate percentage distribution
        grouped_data = data_copy.groupby([attribute_column, label_column], observed=False).size().reset_index(name='count')
        total_per_group = grouped_data.groupby(attribute_column, observed=False)['count'].transform('sum')
        grouped_data['percentage'] = (grouped_data['count'] / total_per_group) * 100
        
        # Interactive plot for percentages
        fig = px.bar(
            grouped_data,
            x=attribute_column,
            y='percentage',
            color=label_column,
            barmode='group',
            labels={'percentage': 'Percentage (%)', attribute_column: f'{attribute_column.capitalize()} Group'},
            title=f'Percentage Distribution of {label_column.capitalize()} by {attribute_column.capitalize()} Group'
        )
    else:
        # Interactive plot for counts
        grouped_data = data_copy.groupby([attribute_column, label_column], observed=False).size().reset_index(name='count')
        
        # Add empty categories if necessary (ensure that every category has a value even if it's 0)
        all_categories = pd.DataFrame({attribute_column: data_copy[attribute_column].cat.categories})
        grouped_data = pd.merge(all_categories, grouped_data, on=attribute_column, how='left').fillna(0)

        # Ensure the categories are ordered correctly
        grouped_data[attribute_column] = pd.Categorical(grouped_data[attribute_column], categories=data_copy[attribute_column].cat.categories, ordered=True)
        
        # Interactive plot for counts
        fig = px.bar(
            grouped_data,
            x=attribute_column,
            y='count',
            color=label_column,
            barmode='group',
            labels={'count': 'Count', attribute_column: f'{attribute_column.capitalize()} Group'},
            title=f'Distribution of {label_column.capitalize()} by {attribute_column.capitalize()} Group'
        )
    
    # Set the height and width of the graph and other layout adjustments
    fig.update_layout(
        xaxis_title=f'{attribute_column.capitalize()} Group', 
        yaxis_title='Count' if display_mode == 'count' else 'Percentage (%)',
        height=height,  # Set the height of the graph
        width=width     # Set the width of the graph
    )
    
    fig.show()



def create_nominal_attribute_pie_chart(data, attribute_column, title='Distribution of Nominal Attribute', 
                                       width=500, height=500, colors=None, include_missing_as_category=False):
    """
    Creates and displays an interactive pie chart for the distribution of a nominal attribute in the given DataFrame.
    
    Parameters:
    - data: pandas DataFrame containing the data.
    - attribute_column: str, the name of the nominal (categorical) attribute to visualize.
    - title: str, the title of the pie chart (default is 'Distribution of Nominal Attribute').
    - width: int, the width of the chart (default is 500).
    - height: int, the height of the chart (default is 500).
    - colors: list of str, color scheme for the chart slices (default is None).
    - include_missing_as_category: bool, whether to treat missing values (NaNs) as a separate category (default is False).
    
    Returns:
    - None. Displays the interactive pie chart.
    """
    
    # Check for NaN values in the attribute column
    if data[attribute_column].isna().any():
        print("\033[91mWarning: The data contains NaN values!\033[0m")
    
    # Work with a copy of the original data
    data_copy = data.copy()
    
    if include_missing_as_category:
        # If including missing values as a category, mark NaNs as a separate category
        data_copy[attribute_column] = data_copy[attribute_column].fillna('Missing')
    
    # Get the counts of each unique category in the attribute column
    value_counts = data_copy[attribute_column].value_counts()
    
    # Create the pie chart
    fig = px.pie(
        names=value_counts.index, 
        values=value_counts, 
        title=title, 
        color_discrete_sequence=colors,  # Optional: custom color palette
        hole=0.0  # Full pie chart
    )
    
    # Customize the appearance of the chart
    fig.update_traces(
        hoverinfo="label+percent+value",  # Information displayed on hover
        textinfo="percent"  # Display percentage on slices
    )
    
    # Set the layout with custom width and height
    fig.update_layout(
        width=width,
        height=height,
        title_font_size=18  # Adjust font size of the title
    )
    
    # Show the pie chart
    fig.show()


def create_nan_pie_chart(data, column, title='Missing vs Non-Missing Data', width=500, height=500, colors=['#66b3ff', '#ff9999']):
    """
    Creates and displays an interactive pie chart showing the distribution of NaN vs non-NaN values
    in the specified column of the DataFrame.

    Parameters:
    - data: pandas DataFrame containing the data.
    - column: str, the name of the column to visualize.
    - title: str, the title of the pie chart.
    - width: int, the width of the chart.
    - height: int, the height of the chart.
    - colors: list of str, color scheme for the chart slices.
    """
    
    # Check for NaN values in the specified column
    nan_count = data[column].isna().sum()
    non_nan_count = data[column].notna().sum()
    
    # Prepare the data for the pie chart
    nan_status = ['NaN', 'Non-NaN']
    counts = [nan_count, non_nan_count]
    
    # Create the pie chart
    fig = px.pie(
        names=nan_status,
        values=counts,
        title=title,
        color_discrete_sequence=colors,
        hole=0.0
    )
    
    fig.update_traces(
        hoverinfo="label+percent+value",
        textinfo="percent"
    )
    
    fig.update_layout(
        width=width,
        height=height,
        title_font_size=18
    )
    
    fig.show()


def create_binned_attribute_pie_chart(data, attribute_column, bins, labels, title='Distribution of Binned Attribute', 
                                      width=500, height=500, colors=None, include_missing_as_category=False):
    """
    Creates and displays an interactive pie chart for the distribution of a binned attribute in the given DataFrame.
    
    Parameters:
    - data: pandas DataFrame containing the data.
    - attribute_column: str, the name of the column with the attribute data to be binned.
    - bins: list, range boundaries for categorization (e.g., age bins).
    - labels: list, labels for the binned groups (e.g., ['0-4', '4-14', '14-18', '18-21', '21-35', '35-65', '65+']).
    - title: str, the title of the pie chart (default is 'Distribution of Binned Attribute').
    - width: int, the width of the chart (default is 500).
    - height: int, the height of the chart (default is 500).
    - colors: list of str, color scheme for the chart slices (default is None).
    - include_missing_as_category: bool, whether to treat missing values (NaNs) as a separate category (default is False).
    
    Returns:
    - None. Displays the interactive pie chart.
    """
    
    # Check for NaN values in the attribute column
    if data[attribute_column].isna().any():
        print("\033[91mWarning: The data contains NaN values!\033[0m")
    
    # Work with a copy of the original data
    data_copy = data.copy()
    
    # Create binned attribute groups
    data_copy['binned_group'] = pd.cut(data_copy[attribute_column], bins=bins, labels=labels, right=False)
    
    if include_missing_as_category:
        # If including missing values as a category, mark NaNs as a separate category
        data_copy['binned_group'] = data_copy['binned_group'].cat.add_categories(['Missing'])
        data_copy['binned_group'] = data_copy['binned_group'].fillna('Missing')
    
    # Get the counts of each bin group, including missing if treated as a category
    value_counts = data_copy['binned_group'].value_counts()
    
    # Create the pie chart
    fig = px.pie(
        names=value_counts.index, 
        values=value_counts, 
        title=title, 
        color_discrete_sequence=colors,  # Optional: custom color palette
        hole=0.0  # Full pie chart
    )
    
    # Customize the appearance of the chart
    fig.update_traces(
        hoverinfo="label+percent+value",  # Information displayed on hover
        textinfo="percent"  # Display percentage on slices
    )
    
    # Set the layout with custom width and height
    fig.update_layout(
        width=width,
        height=height,
        title_font_size=18  # Adjust font size of the title
    )
    
    # Show the pie chart
    fig.show()



def plot_binned_attribute_and_categorical_attribute_interaction(data, binned_attribute, bins, bin_labels, 
                                                                categorical_attribute, label, characteristic_value,
                                                                width=600, height=600):
    """
    Function to plot interaction between a binned numerical attribute and a specified categorical attribute.
    
    Parameters:
    - data: Pandas DataFrame containing the dataset.
    - binned_attribute: The column name of the numerical attribute to bin (e.g., 'age').
    - bins: List of bin edges for the binned attribute.
    - bin_labels: List of labels corresponding to the bins.
    - categorical_attribute: The column name for the categorical attribute to analyze (e.g., 'device_type').
    - label: The column representing the metric to analyze (e.g., 'click').
    - characteristic_value: The specific value within the label column to be considered (e.g., 1 for 'click').
    - width: Width of the heatmap plot (default is 600).
    - height: Height of the heatmap plot (default is 600).
    
    Returns:
    - A plotly heatmap of the interaction between the binned attribute and the categorical attribute.
    """
    # Create a copy of the data to avoid modifying the original DataFrame
    data = data.copy()

    # Create binned attribute column
    data['binned_attribute'] = pd.cut(data[binned_attribute], bins=bins, labels=bin_labels, right=False)

    # Filter data where the label matches the characteristic value
    data['label_match'] = (data[label] == characteristic_value).astype(int)

    # Create the pivot table with 'sum' and 'size' aggregations for the categorical attribute
    interaction_table = data.pivot_table(
        index='binned_attribute', 
        columns=categorical_attribute, 
        values='label_match', 
        aggfunc='mean',
        observed=False  # Explicitly setting observed=False to avoid future warnings
    )

    # Create the Plotly heatmap
    fig = px.imshow(
        interaction_table.T,  # Transpose for better visualization
        labels={
            'x': binned_attribute.capitalize(), 
            'y': categorical_attribute.capitalize(), 
            'color': f'{label.capitalize()} = {characteristic_value} Rate'
        },
        title=f"P({label.capitalize()} = {characteristic_value} | {binned_attribute.capitalize()}, {categorical_attribute.capitalize()})",
        color_continuous_scale='YlGnBu',
        width=width,
        height=height
    )

    # Show the figure
    fig.show()


def plot_categorical_attribute_interaction(data, attribute1, attribute2, label, characteristic_value,
                                           width=600, height=600):
    """
    Function to plot interaction between two categorical attributes.
    
    Parameters:
    - data: Pandas DataFrame containing the dataset.
    - attribute1: The column name for the first categorical attribute (e.g., 'device_type').
    - attribute2: The column name for the second categorical attribute (e.g., 'time_of_day').
    - label: The column representing the metric to analyze (e.g., 'click').
    - characteristic_value: The specific value within the label column to be considered (e.g., 1 for 'click').
    - width: Width of the heatmap plot (default is 600).
    - height: Height of the heatmap plot (default is 600).
    
    Returns:
    - A plotly heatmap of the interaction between the two categorical attributes.
    """
    # Create a copy of the data to avoid modifying the original DataFrame
    data = data.copy()

    # Filter data where the label matches the characteristic value
    data['label_match'] = (data[label] == characteristic_value).astype(int)

    # Create the pivot table with 'mean' aggregation for the two categorical attributes
    interaction_table = data.pivot_table(
        index=attribute1, 
        columns=attribute2, 
        values='label_match', 
        aggfunc='mean',
        observed=False  # Explicitly setting observed=False to avoid future warnings
    )

    # Create the Plotly heatmap
    fig = px.imshow(
        interaction_table,
        labels={
            'x': attribute2.capitalize(), 
            'y': attribute1.capitalize(), 
            'color': f'{label.capitalize()} = {characteristic_value} Rate'
        },
        title=f"P({label.capitalize()} = {characteristic_value} | {attribute1.capitalize()}, {attribute2.capitalize()})",
        color_continuous_scale='YlGnBu',
        width=width,
        height=height
    )

    # Show the figure
    fig.show()


def interactive_kde(data, column):
    """
    Creates an interactive KDE plot for a continuous column in the DataFrame.

    Parameters:
        data (pd.DataFrame): The pandas DataFrame containing the data.
        column (str): The name of the continuous column for the KDE plot.

    Returns:
        plotly.graph_objects.Figure: An interactive KDE plot.
    """
    if column not in data.columns:
        raise ValueError(f"Column '{column}' not found in the DataFrame.")
    
    if not pd.api.types.is_numeric_dtype(data[column]):
        raise ValueError(f"Column '{column}' is not continuous. Please select a numeric column.")
    
    # Drop NaN values in the selected column
    valid_data = data[column].dropna()

    if valid_data.empty:
        raise ValueError(f"Column '{column}' has no valid data after removing NaN values.")
    
    # Create KDE plot
    fig = ff.create_distplot([valid_data], [column], show_hist=False, curve_type='kde')
    fig.update_layout(
        title=f"Interactive KDE Plot of '{column}'",
        xaxis_title=column,
        yaxis_title="Density",
        template="plotly_white",
        height=600,
        width=800
    )

    fig.show()


def chi_square_heatmap(data, list_of_attributes, list_of_attributes_to_encode, 
                       continuous_attributes=None, bins=None, alpha=0.05, figsize=(12, 12)):
    """
    Performs the Chi-Square test for each combination of selected attributes (both categorical and binned continuous attributes)
    and creates a table with p-values where background color of cells is green for p-values <= alpha and white for those > alpha.
    
    Parameters:
    - data (pd.DataFrame): The input DataFrame containing the data to be analyzed.
    - list_of_attributes (list): List of attributes to include in the Chi-Square test.
    - list_of_attributes_to_encode (list): List of attributes to encode using LabelEncoder. Missing values will be replaced with a dummy placeholder.
    - continuous_attributes (list, optional): List of continuous attributes to bin into categories. Defaults to None.
    - bins (list, optional): List of bin edges for the continuous attributes. Defaults to None.
    - alpha (float, optional): Significance level for p-value. Defaults to 0.05.
    - figsize (tuple, optional): The size of the figure. Defaults to (12, 12).
    
    Returns:
    - None
    """
    # Create a copy of the input DataFrame
    df_encoded = data.copy()
    
    # Fill missing values with a placeholder
    df_encoded[list_of_attributes_to_encode] = df_encoded[list_of_attributes_to_encode].fillna("Missing")
    
    # Encode categorical attributes using LabelEncoder
    le = LabelEncoder()
    for col in list_of_attributes_to_encode:
        df_encoded[col] = le.fit_transform(df_encoded[col])
    
    # If continuous attributes are provided, bin them into categories
    if continuous_attributes and bins:
        for attr in continuous_attributes:
            df_encoded[attr] = pd.cut(df_encoded[attr], bins=bins, labels=False, include_lowest=True)
            list_of_attributes.append(attr)  # Add binned attribute to the list of attributes for Chi-Square

    # Initialize a matrix to store p-values
    p_values_matrix = pd.DataFrame(np.ones((len(list_of_attributes), len(list_of_attributes))),
                                   index=list_of_attributes, columns=list_of_attributes)
    
    # Compute Chi-Square test for each pair of attributes
    for i, attr1 in enumerate(list_of_attributes):
        for j, attr2 in enumerate(list_of_attributes):
            if i < j:  # Avoid redundant calculations
                contingency_table = pd.crosstab(df_encoded[attr1], df_encoded[attr2])
                _, p_value, _, _ = chi2_contingency(contingency_table)
                p_values_matrix.loc[attr1, attr2] = p_value
                p_values_matrix.loc[attr2, attr1] = p_value  # Symmetric matrix

    # Function to apply color styling
    def color_cell(val):
        if val <= alpha:
            return 'background-color: green;'
        else:
            return 'background-color: white;'
    
    # Apply styling to the p-values table using map (instead of applymap)
    styled_p_values = p_values_matrix.style.applymap(color_cell)
    
    # Display the styled table
    return styled_p_values



def plot_binned_attribute_dashboard(data, attribute_column='age', label_column='click',
                                    bins=[0, 4, 14, 18, 21, 35, 65, float('inf')],
                                    labels=['Toddler (0-4)', 'Kid (4-14)', 'Adolescent (14-18)',
                                            'Late Adolescence (18-21)', 'Early Adulthood (21-35)',
                                            'Middle Adulthood (35-65)', 'Later Adulthood (65+)'],
                                    display_modes=['percentage', 'count'], 
                                    pie_chart_title='Distribution of Binned Attribute',
                                    include_missing_as_category=True,
                                    bar_chart_height=600, bar_chart_width=800, 
                                    pie_chart_height=600, pie_chart_width=600):
    """
    Automatically generates a dashboard with three plots for binned attributes:
    1. Percentage distribution of label by binned attribute.
    2. Count distribution of label by binned attribute.
    3. Pie chart of binned attribute groups.
    
    Parameters:
    - data: pandas DataFrame containing the data.
    - attribute_column: str, the name of the column with the attribute data (default is 'age').
    - label_column: str, the name of the label column (default is 'click').
    - bins: list, boundaries for categorization (default corresponds to age bins).
    - labels: list, labels for the binned groups (default corresponds to age group names).
    - display_modes: list of str, modes for the bar plots ('percentage', 'count').
    - pie_chart_title: str, title for the pie chart (default is 'Distribution of Binned Attribute').
    - include_missing_as_category: bool, whether to treat missing values as a separate category (default is True).
    - bar_chart_height: int, height for bar charts (default is 600).
    - bar_chart_width: int, width for bar charts (default is 800).
    - pie_chart_height: int, height for the pie chart (default is 600).
    - pie_chart_width: int, width for the pie chart (default is 600).
    
    Returns:
    - None. Displays the three interactive plots.
    """

    # Check if any missing values exist
    if data[attribute_column].isna().any():
        print("\033[91mWarning: The data contains NaN values!\033[0m")
    
    # Work on a copy of the data
    data_copy = data.copy()
    data_copy['binned_group'] = pd.cut(data_copy[attribute_column], bins=bins, labels=labels, right=False)
    
    if include_missing_as_category:
        data_copy['binned_group'] = data_copy['binned_group'].cat.add_categories(['Missing'])
        data_copy['binned_group'] = data_copy['binned_group'].fillna('Missing')
    
    # Plot each mode of bar chart
    for display_mode in display_modes:
        if display_mode == 'percentage':
            grouped_data = data_copy.groupby(['binned_group', label_column], observed=False).size().reset_index(name='count')
            total_per_group = grouped_data.groupby('binned_group', observed=False)['count'].transform('sum')
            grouped_data['percentage'] = (grouped_data['count'] / total_per_group) * 100
            y_axis = 'percentage'
            y_label = 'Percentage (%)'
        else:
            grouped_data = data_copy.groupby(['binned_group', label_column], observed=False).size().reset_index(name='count')
            y_axis = 'count'
            y_label = 'Count'
        
        fig = px.bar(
            grouped_data,
            x='binned_group',
            y=y_axis,
            color=label_column,
            barmode='group',
            labels={y_axis: y_label, 'binned_group': f'{attribute_column.capitalize()} Group'},
            title=f'{y_label} Distribution of {label_column.capitalize()} by {attribute_column.capitalize()} Group'
        )
        fig.update_layout(height=bar_chart_height, width=bar_chart_width)
        fig.show()

    # Generate the pie chart
    value_counts = data_copy['binned_group'].value_counts()
    fig = px.pie(
        names=value_counts.index,
        values=value_counts,
        title=pie_chart_title,
        hole=0.0  # Full pie chart
    )
    fig.update_traces(
        hoverinfo="label+percent+value",
        textinfo="percent"
    )
    fig.update_layout(
        height=pie_chart_height,
        width=pie_chart_width,
        title_font_size=18
    )
    fig.show()


def plot_nominal_attribute_dashboard(data, attribute_column='gender', label_column='click', 
                                     bar_chart_height=600, bar_chart_width=800, pie_chart_height=600, 
                                     pie_chart_width=600, include_missing_as_category=True):
    """
    Automatically generates a dashboard with:
    1. Percentage distribution of a label by nominal attribute groups.
    2. Count distribution of a label by nominal attribute groups.
    3. Pie chart of the nominal attribute gruops.

    Parameters:
    - data: pandas DataFrame containing the data.
    - attribute_column: str, the name of the nominal attribute column (default is 'gender').
    - label_column: str, the name of the label column (default is 'click').
    - bar_chart_height: int, the height of the bar charts (default is 600).
    - bar_chart_width: int, the width of the bar charts (default is 800).
    - pie_chart_height: int, the height of the pie chart (default is 600).
    - pie_chart_width: int, the width of the pie chart (default is 600).
    - include_missing_as_category: bool, whether to treat missing values as a separate category (default is True).

    Returns:
    - None. Displays all three interactive plots.
    """
    # 1. Percentage distribution of the label by nominal attribute
    plot_discrete_label_by_nominal_attribute(
        data=data, 
        attribute_column=attribute_column, 
        label_column=label_column, 
        display_mode='percentage', 
        height=bar_chart_height, 
        width=bar_chart_width, 
        include_missing_as_category=include_missing_as_category
    )

    # 2. Count distribution of the label by nominal attribute
    plot_discrete_label_by_nominal_attribute(
        data=data, 
        attribute_column=attribute_column, 
        label_column=label_column, 
        display_mode='count', 
        height=bar_chart_height, 
        width=bar_chart_width, 
        include_missing_as_category=include_missing_as_category
    )

    # 3. Pie chart of the nominal attribute distribution
    create_nominal_attribute_pie_chart(
        data=data, 
        attribute_column=attribute_column, 
        title=f'Distribution of {attribute_column.capitalize()}', 
        width=pie_chart_width, 
        height=pie_chart_height, 
        include_missing_as_category=include_missing_as_category
    )



def most_frequent_when_missing(data, missing_attrs, target_attrs, pie_chart_width=500, pie_chart_height=500):
    """
    Finds the most frequent values of target attributes for each specified attribute that is missing (NaN)
    and displays the results with percentages and an interactive pie chart.

    Parameters:
        data (pd.DataFrame): The pandas DataFrame containing the data.
        missing_attrs (list of str): List of column names where values are missing (NaN).
        target_attrs (list of str): List of column names whose values we want to analyze.
        pie_chart_width (int): Width of the pie chart. Default is 500.
        pie_chart_height (int): Height of the pie chart. Default is 500.

    Returns:
        dict: A nested dictionary where each key corresponds to a missing attribute,
              and each value is a dictionary with target attributes as keys and
              DataFrames of most frequent values (with percentages) as values.
    """
    if not isinstance(missing_attrs, list):
        raise ValueError("missing_attrs must be a list of column names.")
    if not isinstance(target_attrs, list):
        raise ValueError("target_attrs must be a list of column names.")
    
    result = {}
    for missing_attr in missing_attrs:
        result[missing_attr] = {}
        missing_data = data[data[missing_attr].isna()]
        
        for target_attr in target_attrs:
            most_frequent_values = (
                missing_data[target_attr]
                .value_counts(dropna=False)
                .reset_index()
            )
            most_frequent_values.columns = [target_attr, 'Count']
            
            # Add a percentage column
            most_frequent_values['Percentage'] = (
                most_frequent_values['Count'] / most_frequent_values['Count'].sum() * 100
            ).round(2)
            
            # Store the result in the nested dictionary
            result[missing_attr][target_attr] = most_frequent_values
            
            # Display the DataFrame
            print(f"Results for missing '{missing_attr}', target '{target_attr}':")
            display(most_frequent_values)
            
            # Generate and show the pie chart
            fig = px.pie(
                most_frequent_values,
                names=target_attr,
                values='Count',
                title=f"Distribution of '{target_attr}' for missing '{missing_attr}'",
                width=pie_chart_width,
                height=pie_chart_height
            )
            fig.update_traces(textinfo='percent+label')
            fig.show()
    
    #return result





def plot_missing_values_hist(data: pd.DataFrame, attributes: list):
    """
    Plots an interactive histogram showing the percentage of rows containing at least 1, 2, ..., missing values
    in the specified attributes. Hovering over bars displays the absolute count of affected rows.
    
    The number of rows with no missing values is printed below the chart instead of being included in the plot.

    Parameters:
    data (pd.DataFrame): The input DataFrame.
    attributes (list): List of column names to check for missing values.
    """
    missing_counts = data[attributes].isnull().sum(axis=1)

    # Compute percentage and absolute count of rows with at least k missing values
    missing_data = {
        "At Least k Missing Values": list(range(1, len(attributes) + 1)),
        "Percentage of Rows (%)": [(missing_counts >= k).mean() * 100 for k in range(1, len(attributes) + 1)],
        "Absolute Count": [(missing_counts >= k).sum() for k in range(1, len(attributes) + 1)]
    }

    df_missing = pd.DataFrame(missing_data)

    # Get count of complete rows (exactly 0 missing values)
    complete_rows = (missing_counts == 0).sum()

    # Define color scale: High percentages (bad) in red, low percentages (good) in green
    fig = px.bar(df_missing, 
                 x="At Least k Missing Values", 
                 y="Percentage of Rows (%)", 
                 hover_data={"Absolute Count": True}, 
                 labels={"Percentage of Rows (%)": "Percentage of Rows"}, 
                 color="Percentage of Rows (%)",
                 color_continuous_scale=["green", "yellow", "red"])

    fig.update_traces(textposition='none')  # Remove text labels from bars
    fig.update_layout(
        title="Percentage of Rows with Missing Values",
        xaxis_title="At Least k Missing Values",
        yaxis_title="Percentage of Rows (%)",
        hovermode="x"
    )

    fig.show()

    # Print number of complete rows below the chart
    print(f"Number of complete rows (no missing values): {complete_rows}")

