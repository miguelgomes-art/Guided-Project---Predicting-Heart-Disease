"""
# Guided Project - Predicting Heart Disease

## Introduction
The World Health Organization (WHO) estimates that 17.9 million people die from cardiovascular diseases (CVDs) every year.

There are multiple risk factors that could contribute to CVD in an individual, such as unhealthy diet, lack of physical activity, or mental illness. Identifying these risk factors early on could help prevent many premature deaths.

We are working for an R&D company that focuses on providing healthcare solutions. The company has collected anonymized data from multiple hospitals on several patients. The dataset includes relevant information for each patient, such as their personal information and some medical data, including whether or not they have had heart disease before.

We are tasked with using the dataset to accurately predict the likelihood of a new patient having heart disease in the future. The dataset has the following features:

    Age: age of the patient [years]
    Sex: sex of the patient [M: Male, F: Female]
    ChestPainType: chest pain type [TA: Typical Angina, ATA: Atypical Angina, NAP: Non-Anginal Pain, ASY: Asymptomatic]
    RestingBP: resting blood pressure [mm Hg]
    Cholesterol: serum cholesterol [mm/dl]
    FastingBS: fasting blood sugar [1: if FastingBS > 120 mg/dl, 0: otherwise]
    RestingECG: resting electrocardiogram results [Normal: Normal, ST: having ST-T wave abnormality (T wave inversions and/or ST elevation or depression of > 0.05 mV), LVH: showing probable or definite left ventricular hypertrophy by Estes' criteria]
    MaxHR: maximum heart rate achieved [Numeric value between 60 and 202]
    ExerciseAngina: exercise-induced angina [Y: Yes, N: No]
    Oldpeak: oldpeak = ST [Numeric value measured in depression]
    ST_Slope: the slope of the peak exercise ST segment [Up: upsloping, Flat: flat, Down: downsloping]
    HeartDisease: output class [1: heart disease, 0: Normal]
"""

#Import the libraries 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
import seaborn as sns
import numpy as np

#Import the dataset and explore
h_disease = pd.read_csv('heart_disease_prediction.csv')
h_disease.head()
h_disease.shape
h_disease.info()
h_disease.dtypes.value_counts()
h_disease.describe()

"""The statistics tell us:

the average age of patients is 53;
more that 50 percent of patients have hear disease;
the median for Cholesterol is higher than its mean by roughly 25 mm/dl, indicating that it could be a left-skewed distribution with a possibility of outliers skewing the distribution;
restingBP and Cholesterol have a minimum value of zero;
there don't seem to be any missing values in these columns.

## EDA: Visualizations"""

#Calculate the number of missing values in all columns.
h_disease.isnull().sum()
object_columns = h_disease.select_dtypes(include='object').columns.tolist()

object_columns

#For every categorical column in the dataset, including HeartDisease and FastingBS: Create a bar chart that displays the number of rows for each category of that column.
object_columns = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 'HeartDisease', 'FastingBS']

for col in object_columns:
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=h_disease, x=col, order=h_disease[col].value_counts().index)

    # Add number labels on top of bars
    for container in ax.containers:
        ax.bar_label(container)

    plt.title(f'Count of categories in {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

#For every categorical column in the dataset, including FastingBS: Create a bar chart that displays the number of rows for each category of that column, grouped by HeartDisease.
object_columns = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 'HeartDisease', 'FastingBS']

for col in object_columns:
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=h_disease, hue = h_disease['HeartDisease'], x=col, order=h_disease[col].value_counts().index)

    # Add number labels on top of bars
    for container in ax.containers:
        ax.bar_label(container)

    plt.title(f'Count of categories in {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

"""The data indicates that men are more likely to develop heart disease than women. The dataset is heavily imbalanced, with 725 male patients compared to only 193 female patients. Such disparity may introduce bias into the model and reduce its reliability when predicting outcomes for female patients in unseen data.

Regarding the target variable, 410 patients were not diagnosed with heart disease, while 508 were. This relatively balanced distribution is advantageous for model training.

A notable pattern emerges in the chest pain variable: 392 patients diagnosed with heart disease presented asymptomatic (ASY) chest pain. Although chest pain is often considered a relevant predictor, the asymptomatic label indicates that many patients with heart disease did not report chest pain as a symptom.

Additionally, a considerable number of patients with fasting blood sugar levels above 120 mg/dl (170 individuals) were diagnosed with heart disease, suggesting a potential association between elevated blood sugar and heart disease incidence.

## Data Cleaning"""

#Count the number of rows that have a 0 value for RestingBP.
h_disease[h_disease['RestingBP']==0].shape

#Count the number of rows that have a 0 value for Cholesterol.
h_disease[h_disease['Cholesterol']==0].shape

#Based on the above two, either: Remove those rows from the dataset, or Replace those values with the median value of the corresponding column and the corresponding HeartDisease value.
clean_h_disease = h_disease.copy()
clean_h_disease = clean_h_disease.drop(clean_h_disease[clean_h_disease['RestingBP']==0].index)

chol_means = clean_h_disease.groupby('HeartDisease')['Cholesterol'].median()
chol_means

clean_h_disease['Cholesterol'] = clean_h_disease.apply(
    lambda row: chol_means[row['HeartDisease']] if row['Cholesterol'] == 0 else row['Cholesterol'], axis=1)

clean_h_disease.describe()

## Feature Selection

#Convert the categorical features into dummy variables.
clean_h_disease = pd.get_dummies(clean_h_disease, drop_first = True)
clean_h_disease.head()

correlations = clean_h_disease.corr().abs()
correlations

#Create a Pearson's correlation heat map. You can use Seaborn's heatmap() function to plot the heat map.
mask = np.triu(np.ones_like(correlations, dtype=bool)) # upper triangle mask

plt.figure(figsize=(16, 8))
sns.heatmap(correlations, mask = mask, annot=True, cmap='coolwarm', fmt='.2f', square=True)
plt.title('Correlation Heatmap (Lower Triangle Only)')
plt.show()

plt.figure(figsize=(16, 8))
sns.heatmap(correlations[correlations > 0.3], mask=mask, annot=True, cmap='coolwarm', fmt='.2f', square=True)
plt.show()

#Identify from the heat map which features are reasonably correlated to HeartDisease.
correlations = clean_h_disease.corr()['HeartDisease'].drop('HeartDisease')
r_squared = correlations ** 2
#Sort by r**2 in descending order
r_squared_sorted = r_squared.sort_values(ascending=False)

# Select top 5 features
top_5_features = r_squared_sorted[0:5]
print('Top 5 features by r**2 (correlation strength):')
top_5_features

## Building a Classifier I

#Split the dataset into training and validation sets. Select a suitable split percentage. Set random_state to a number of your choice to ensure reproducibility.
X = clean_h_disease.drop('HeartDisease', axis=1)
y = clean_h_disease['HeartDisease']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size = 0.20, random_state=417)

#Create a list that contains your selected features as strings.
features = ['Oldpeak', 'Sex_M', 'ExerciseAngina_Y', 'ST_Slope_Flat', 'ST_Slope_Up']

#Iterate over the list. For every iteration: Create a k-NN classifier. Set a value for the number of neighbors. Fit the model to the training data one feature at a time. Evaluate the model on the validation set. Print the accuracy of the model.
for i in features:
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train[[i]], y_train)
    val_acc = knn.score(X_val[[i]], y_val)
    print(f'The k-NN classifier trained on {i} and with k = 3 has an accuracy of \033[1m{val_acc*100:.2f}%\033[0m')

"""The most suitable feature is ST_Slope_Up with an accuracy of about 81 percent.

## Building a Classifier II"""

#Using MinMaxScaler, scale the selected features to the range (0, 1). Create the scaler.Fit and transform the features in the training set using the scaler and save the output.Transform the features in the validation set.
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train[features])
X_val_scaled = scaler.transform(X_val[features])

#Create a k-NN model.
knn = KNeighborsClassifier(n_neighbors=5)
#Fit the model to the training data on the scaled features.
knn.fit(X_train_scaled, y_train)
#Evaluate the model on the scaled features in the validation set.
accuracy = knn.score(X_val_scaled, y_val)
#Calculate and print the accuracy of the model.
print(f'Accuracy: {accuracy*100:.2f}')

"""The accuracy of the models increased by more than 3 percent.

## Hyperparameter Tuning"""

#Split the dataset into training and test sets. Select a split percentage that you think is suitable for this dataset. Set random_state to a number of your choice to ensure reproducibility.Scale the training set.
X = clean_h_disease.drop('HeartDisease', axis=1)
y = clean_h_disease['HeartDisease']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=417)

#Create a dictionary that stores the parameters and values you want to search over as key-value pairs.
features = ['Oldpeak', 'Sex_M', 'ExerciseAngina_Y', 'ST_Slope_Flat', 'ST_Slope_Up']

#Create a GridSearchCV instance using the above model and the dictionary. Make sure to set scoring to accuracy.
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train[features])

#Instantiate a k-NN model.Fit the above instance on the scaled features and corresponding labels.Print out the best score and the best parameters obtained from the grid search.
grid = {'n_neighbors': range(1,50), 'metric': ["minkowski", "manhattan"]}
knn = KNeighborsClassifier()
knn_grid = GridSearchCV(knn, grid, scoring='accuracy')
knn_grid.fit(X_train_scaled, y_train)

knn_grid.best_score_*100, knn_grid.best_params_

"""
Our best model had an accuracy of about85% with 19 n_neighbors and minkowski as the distance metric.

## Model Evaluation on Test Set"""

#Scale the same features from the test set.Predict the model's output on the scaled features from the test set using the best estimate.
X_test_scaled = scaler.transform(X_test[features])
predictions = knn_grid.best_estimator_.predict(X_test_scaled)
accuracy = accuracy_score(y_test, predictions)
print(f" Model Accuracy on test set: {accuracy*100:.2f}")

"""The model achieved an accuracy of approximately 84 percent, which represents a reasonably strong predictive performance. Even so, there is always room to explore additional hyperparameters or alternative modelling strategies to potentially improve this result.

A natural question arises from the evaluation: why does the model perform better on the test set than on the validation set?  
This behaviour may seem counterintuitive, but the explanation becomes clearer when examining the distribution of the data, particularly the Sex feature used during training.

The dataset is heavily imbalanced:

    The full dataset contains 724 male and 193 female patients.

    The training set includes 615 males and 164 females.

    The test set contains 109 males and only 29 females.

This imbalance means that the model is primarily learning patterns associated with male patients. As mentioned earlier, such skewness can introduce bias and reduce the model’s ability to generalize to underrepresented groups—in this case, female patients.

Because the test set also contains relatively few female patients, the model is evaluated mostly on cases that resemble the majority group it was trained on. As a result, the model may appear to perform better on the test set simply because the test data aligns closely with the dominant patterns learned during training. In other words, the model is not necessarily “better”; it is just being tested on data that matches its learned biases."""