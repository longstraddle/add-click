# Ad Click Prediction

## Description
This repository aims to solve a binary classification problem using machine learning. Specifically, it is about predicting whether a user will click on an advertisement or not. The data set comes from [Kaggle](https://www.kaggle.com/datasets/marius2303/ad-click-prediction-dataset).

## Creator
My name is Marcel Friedrich. I study Data Science at the [University of Applied Science](https://www.fh-zwickau.de/english/) in Zwickau, Germany. The time I started working on this project I was in the 3rd semester.

## Directory Structure
📂 ad_click_marcel_friedrich  
├── 📄 README.md  
├── 📂 data  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 X_dummies_one_hot_median_age.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 X_dummies_one_hot_median_age_10k.csv  
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 X_dummies_one_hot_median_age_id_count.csv  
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
│&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── 📄 dnn_1_layer_with_class_weights_200_with_logits_ernesto.ipynb  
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