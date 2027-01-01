# Ad Click Prediction

## Description
This repository aims to solve a binary classification problem using machine learning. Specifically, it is about predicting whether a user will click on an advertisement or not. The data set comes from [Kaggle](https://www.kaggle.com/datasets/marius2303/ad-click-prediction-dataset).

## Creator
My name is Marcel Friedrich. I study Data Science at the [University of Applied Science](https://www.fh-zwickau.de/english/) in Zwickau, Germany. The time I started working on this project I was in the 3rd semester.

## Roadmap
I recommend exploring the notebooks in the following order:
start with the EDA (exploratory_data_analysis.ipynb) to get to know and better understand the data set. Then look at the notebook via dimension reduction (dimension_reduction.ipynb). Then it makes sense to look at the preparations in the preprocessing_all_data.ipynb notebook. Finally, you can take a look at the three models that I have trained. The CatBoost (cat_boost_with_weights.ipynb) has the highest accuracy. In second place is the XGBoost (xgboost_with_weights.ipynb) and the neural net (dnn_1_layer.ipynb) did not perform well.  
The data folder contains all sorts of data that come from preprocessing.  
The trial_and_error folder has some failed work. It exists for documentation reasons.  
The mini_utils.py is a module that I have written. It mainly contains functions that are useful for displaying distributions. Each function has a docstring.

## Setup
The notebooks run with Python 3.10 or 3.11. The versions in requirements.txt match the environment the notebooks were created in, where it is known. preprocessing_all_data.ipynb is stored in [Git LFS](https://git-lfs.com), so install Git LFS before cloning.

```
git clone https://github.com/longstraddle/add-click.git
cd add-click
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

All paths are relative to the folder of the notebook. Running a notebook overwrites its saved outputs.

- **Hyperparameter search:** the CatBoost, XGBoost and neural network notebooks use the package `bias-variance-agent`. It is only available from the package server of the university (requirements-university.txt). Outside of the university network these notebooks can be read, but not run.
- **Missing data:** trial_and_error/dnn_2_layer_with_class_weights_4_with_logits.ipynb also needs the files in `data_balanced`, which were never part of this repository.
- **Raw data:** data/ad_click_dataset.csv is the unchanged [Kaggle data set](https://www.kaggle.com/datasets/marius2303/ad-click-prediction-dataset) by Ciobanu Marius, licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Directory Structure
📂 add-click  
├── 📄 README.md  
├── 📄 requirements.txt  
├── 📄 requirements-university.txt  
├── 📂 data  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 X_dummies_one_hot_median_age.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 X_dummies_one_hot_median_age_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 X_dummies_one_hot_median_age_id_count.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 ad_click_dataset.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 data.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 data_with_id_count.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 x_train_dummies_one_hot.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 x_train_dummies_one_hot_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 x_train_dummies_one_hot_id_count.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 x_val_dummies_one_hot.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 x_val_dummies_one_hot_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 x_val_dummies_one_hot_id_count.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_id_count.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_train_dummies_one_hot.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_train_dummies_one_hot_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_train_dummies_one_hot_id_count.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_val_dummies_one_hot.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_val_dummies_one_hot_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 y_val_dummies_one_hot_id_count.csv    
├── 📄 mini_utils.py  
├── 📄 cat_boost_with_weights.ipynb  
├── 📄 dimension_reduction.ipynb  
├── 📄 exploratory_data_analysis.ipynb  
├── 📄 dnn_1_layer.ipynb  
├── 📄 preprocessing_all_data.ipynb  
├── 📄 xgboost_with_weights.ipynb  
├── 📂 trial_and_error  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 best_model.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 cat_boost_without_weights.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dimension_reduction_id_count.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dimension_reduction.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_logits_weights_on_loss_result_with_relu.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_4_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_100_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_200_with_logits_.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_200_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_300_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_convexcombi_on_loss_with_logits_no_weights_on_val_data.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_convexcombi_on_loss_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_convexcombi_on_val_loss_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_2_layer_logits_weights_on_loss.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_2_layer_with_class_weights_4_with_logits.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_2_layer_with_class_weights_200_(1).ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_2_layer_with_weights.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 ensemble.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 exploratory_data_analysis_redundancies.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 feature_engineering.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 preprocessing.ipynb  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 test_notebook.ipynb  

# Ad click prediction on online advertisements by means of AI

Prof. Dr. Mike Espig, WHZ – University of Applied Sciences Zwickau


This dataset offers valuable insights into user behavior and their interactions with online advertising. The primary goal is to predict whether a user will click on an advertisement based on various demographic, behavioral, and contextual features. The dataset is particularly suitable for building binary classification models, enabling the analysis of factors that influence user engagement with ads.



## Contents
- [Dataset Description](#Dataset-Description)
- [Features Overview](#Features-Overview)
- [Objective](#Objective)

## [Dataset Description](#Contents)

This dataset is designed to capture key elements of **user interactions with online advertisements**, offering a comprehensive view of the factors that may influence whether a user clicks on an ad. Online advertising has become a central component of digital marketing strategies, and understanding user behavior in response to ads is crucial for optimizing ad placement, content, and overall marketing effectiveness. This dataset provides essential data points that can be leveraged to predict user engagement—specifically, whether a user will click on an ad or not.



### Data Structure and Components

The dataset is rich in **user demographic information**, **browsing habits**, and **contextual details** related to how and when an advertisement is displayed. These attributes allow for a multi-dimensional analysis of user behavior, focusing on:

1. **Who** the user is (demographic information like age and gender).
2. **What** the user is doing (browsing activity before seeing the ad).
3. **Where** and **how** the ad is presented (ad position and device type).
4. **When** the user encounters the ad (time of day).

By including these features, the dataset offers a **comprehensive view of the ad interaction journey**, from user attributes to the situational context in which the advertisement is displayed. This level of detail makes it ideal for creating predictive models that can forecast the likelihood of a user clicking on an ad based on these various factors.

### Practical Implications

#### 1.) **User-Centric Analysis**
The combination of user demographics, such as age and gender, along with their device type, provides a window into **audience segmentation**. For instance, knowing which demographic groups tend to interact more with ads on mobile devices versus desktops can lead to better-targeted advertising campaigns. Understanding these patterns helps marketers develop more effective **personalized marketing strategies** that resonate with specific segments of users.

#### 2.) **Behavioral Insights**
Browsing history prior to ad interaction is an especially valuable feature. It gives insights into the user's **current mindset or intent**—for example, someone browsing shopping websites might be more receptive to ads for consumer goods than someone browsing educational sites. Such behavioral signals are critical for **real-time ad targeting**, where understanding a user's online journey can help predict their readiness to engage with certain types of ads.

#### 3.) **Contextual Advertising**
The dataset also focuses on **contextual factors** such as the **position of the ad** on the webpage and the **time of day** the ad is displayed. This is highly relevant in the practical context of **ad placement strategies**. Research has shown that users respond differently to ads depending on their placement (e.g., ads placed at the top of the page may catch more attention than those placed on the side or bottom). Additionally, the time of day can influence user behavior, as engagement with ads may vary depending on whether users are browsing during work hours, leisure time, or late at night. This allows businesses to **schedule ads more effectively** and optimize placement for maximum impact.

#### 4.) **Machine Learning Applications**
The data's structure is especially suited for **binary classification tasks**, which aim to predict whether a user will click on an ad (binary target variable: click/no-click). This makes the dataset ideal for developing and training machine learning models such as **logistic regression, decision trees, random forests, or neural networks**, which are commonly used in advertising analytics. By training these models, businesses can predict with higher accuracy which users are likely to engage with ads and can adjust ad delivery in real-time based on predicted user behavior.

### Business Value

From a business perspective, this dataset holds substantial potential for improving **advertising ROI (Return on Investment)**. Accurately predicting which users are more likely to engage with ads means that businesses can allocate their ad spend more efficiently, **targeting high-value users** rather than broadcasting ads to a broad audience. This leads to:

- **Cost reduction**: By avoiding wasted impressions on users unlikely to click, advertising costs can be reduced.
- **Higher engagement rates**: By delivering ads that are more relevant to users' interests, businesses can see increased click-through rates (CTR).
- **Better customer insights**: The data offers businesses deeper insights into their audience's behaviors and preferences, which can inform not only ad strategies but also broader marketing and product development efforts.

### Concluding Practical Significance

The dataset is not just a theoretical exercise in predictive modeling but provides practical and actionable insights that can significantly enhance how businesses approach **digital advertising**. By applying machine learning models to this data, organizations can **optimize ad placement, improve targeting accuracy, and ultimately increase user engagement**, all of which lead to better **conversion rates and profitability**. In a digital economy where competition for user attention is fierce, datasets like this one provide the foundational insights needed to create more efficient, effective, and user-friendly advertising experiences.

## [Features Overview](#Contents)

The dataset consists of a diverse set of features, capturing both demographic and behavioral aspects of users as well as contextual details of the advertisement itself. These features provide essential information for understanding and predicting user interactions with online ads, especially focusing on whether a user will click on an ad or not.

| **Feature**         | **Description**                                                                                              | **Practical Importance**                                                                                                                                                                                                                                                                                                  |
|---------------------|--------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `id`                | Unique identifier for each user.                                                                              | Used for data management and ensuring distinct entries for each user. While not directly contributing to predictions, it helps maintain dataset integrity.                                                                                                                                                                |
| `full_name`         | User's name, anonymized for privacy.                                                                          | Ensures the dataset adheres to privacy standards while maintaining the individuality of user data. Though anonymized, it allows for analysis at an individual level without compromising personal identity.                                                                                                               |
| `age`               | Age of the user, ranging from 18 to 64 years.                                                                 | Age is a significant demographic factor influencing user preferences and behaviors. Different age groups may engage differently with ads, making it crucial for segmenting the audience for personalized ad targeting.                                                                                                     |
| `gender`            | Gender of the user, categorized as Male, Female, or Non-Binary.                                                | Gender impacts user behavior and can influence ad engagement. Different genders may respond differently to various types of advertisements, enabling targeted marketing strategies that resonate with specific gender groups.                                                                                              |
| `device_type`       | Type of device used to view the ad: Mobile, Desktop, or Tablet.                                                | Device type affects user interaction with ads due to varying user experiences on different devices. Mobile users may exhibit quick engagements, while desktop users may be more deliberate, necessitating adjustments in ad design and placement strategies.                                                                |
| `ad_position`       | Position of the ad on the webpage: Top, Side, or Bottom.                                                      | Ad placement plays a key role in visibility and engagement. Ads at the top of a page are more likely to attract attention than those placed at the bottom. Optimizing ad positioning can increase click-through rates, providing better insights for ad placement strategies.                                                  |
| `browsing_history`  | User's browsing activity before seeing the ad, such as Shopping, News, Entertainment, Education, Social Media. | Browsing history is a key behavioral indicator, helping to predict user intent. Understanding what users were doing before seeing the ad gives valuable context, allowing for better real-time ad targeting based on user interests and recent activities.                                                                  |
| `time_of_day`       | Time when the ad was viewed: Morning, Afternoon, Evening, or Night.                                           | Time of day affects user behavior and engagement. Users might interact differently with ads depending on their routines—such as higher engagement during leisure hours versus work hours. Optimizing the time ads are shown can maximize their effectiveness based on the user’s daily schedule.                             |
| `click`             | Target label indicating whether the user clicked on the ad: 1 (clicked) or 0 (did not click).                 | The primary outcome of interest in the dataset, determining user engagement with ads. This binary variable serves as the target for prediction models, allowing researchers and marketers to assess which combinations of user and contextual factors lead to clicks and ultimately improve ad targeting and performance.       |

### Summary of Features and Their Impact

- **Demographic factors** (age, gender) enable audience segmentation, which is critical for personalized advertising strategies.
- **Behavioral attributes** (browsing history, device type) provide insight into the user's context and mindset when interacting with ads.
- **Contextual elements** (ad position, time of day) allow for optimization of ad display in terms of timing and placement, ensuring maximum visibility and engagement.
- **Click outcome** serves as the target variable, providing direct feedback on the effectiveness of ad targeting strategies and offering a measurable outcome for machine learning models to predict.

By understanding and utilizing these features, businesses can develop more effective, data-driven advertising strategies that improve **targeting accuracy**, **ad placement**, and ultimately, **user engagement**.

## [Objective](#Contents)

The primary objective of this dataset is to facilitate the prediction of **whether a user will click on an online advertisement**, by analyzing and leveraging **demographic**, **behavioral**, and **contextual data**. This objective aligns with the broader goal of understanding the complex factors that influence user interactions with online advertisements, ultimately contributing to more effective and personalized digital marketing strategies.

To achieve this, the dataset provides a rich collection of features that capture various aspects of user behavior and the context in which advertisements are displayed. The overarching aim is to uncover patterns and drivers that lead to a user's decision to click or not click on an ad, thereby enabling the development of predictive models that can forecast user behavior in similar future contexts.

### Building Classification Models for Prediction

The first key goal of this dataset is to **build binary classification models** that can predict whether a user will click on an advertisement. The classification task involves using machine learning algorithms, such as logistic regression, decision trees, random forests, or more complex deep learning models, to analyze the relationship between the input features (demographic, behavioral, and contextual) and the target variable (click or no click).

The practical importance of this goal lies in its ability to **automate and scale decision-making processes** for online advertisers. By developing robust classification models, businesses can predict in real-time which users are most likely to engage with ads, enabling them to adjust their advertising strategies dynamically. This predictive capability offers the potential to improve the efficiency of online advertising campaigns by focusing resources on users with a higher probability of engagement, thereby increasing return on investment (ROI).

###  Identifying Key Factors Influencing User Engagement

A central component of this objective is to **identify the key factors** that drive user engagement with online advertisements. By examining the relationships between the various features in the dataset (such as age, gender, browsing history, and ad position) and the likelihood of clicking on an ad, researchers and marketers can gain a deeper understanding of user behavior.

Understanding the influence of demographic factors (e.g., how age or gender affects click likelihood) or contextual factors (e.g., how ad position or time of day impacts user attention) enables businesses to make **data-driven decisions** in designing their marketing strategies. For example, certain demographic groups may be more likely to engage with ads at specific times of the day, or users viewing ads in a particular position on the webpage (such as at the top) may show higher engagement levels. Insights gained from such analyses can guide more effective **audience segmentation** and **content personalization**, ensuring that ads are tailored to the preferences and behaviors of different user groups.

###  Optimizing Ad Targeting and Placement

The final key goal of this dataset is to **optimize ad targeting and placement** in order to improve both **ad performance** and **user experience**. By leveraging the insights gained from the predictive models and the identified factors influencing engagement, marketers can develop strategies to deliver ads in a way that maximizes the likelihood of a positive interaction.

This goal addresses several aspects of advertising optimization:
- **Ad Targeting**: Predictive models can be used to identify users who are more likely to engage with specific ads, allowing for **personalized targeting**. Personalized ads based on user demographics, browsing history, and contextual information are more likely to resonate with the user, leading to higher click-through rates and ultimately better conversion rates.
- **Ad Placement**: The dataset also enables optimization of where and when ads are displayed. For instance, if certain ad positions (e.g., top of the page) are found to be more effective, or if engagement is higher at specific times of day (e.g., during the evening), advertisers can strategically adjust their ad delivery to **maximize visibility and engagement**.
- **User Experience**: A crucial byproduct of ad targeting optimization is the improvement of the overall **user experience**. Ads that are more relevant to the user's interests and shown at the right time in the right context are less likely to be perceived as intrusive or irrelevant, thereby enhancing the user’s online experience while maintaining or increasing engagement.

###  Broader Implications

Beyond the immediate practical applications of improving ad targeting and placement, the insights derived from this dataset contribute to the broader field of **consumer behavior analysis**. Understanding the subtle drivers of user engagement with ads can provide valuable lessons for various sectors of digital marketing, consumer psychology, and data science. This dataset can serve as a foundation for academic research in fields like **behavioral economics** or **data-driven marketing**, where predicting consumer decisions based on limited data is a central theme.

Moreover, the methodologies developed from working with this dataset can have implications beyond the domain of online advertising, potentially extending to other areas of **predictive analytics** such as recommendation systems, customer relationship management (CRM), and personalized content delivery.

###  Summary

In summary, the primary objective of this dataset is to build predictive models that forecast whether a user will click on an advertisement, while also identifying the key factors that influence such behavior. The key goals include:
- **Developing classification models** to predict user engagement (click or no-click).
- **Uncovering the drivers of user behavior**, helping businesses understand what factors increase ad engagement.
- **Optimizing ad targeting and placement**, leading to more efficient and effective online advertising campaigns, while improving the overall user experience.

Through these goals, this dataset provides valuable tools for improving the effectiveness of digital marketing strategies, optimizing advertising ROI, and contributing to broader academic research on user behavior and predictive modeling.