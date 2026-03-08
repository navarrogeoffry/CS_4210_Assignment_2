#-------------------------------------------------------------------------
# AUTHOR: Geoffry Navarro
# FILENAME: decision_tree_2.py
# SPECIFICATION: Train/test 3 decision tree models (max depth=5),
#                finding average accuracy over 10 runs for each training set.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 6 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd

dataSets = ['contact_lens_training_1.csv', 
            'contact_lens_training_2.csv',
            'contact_lens_training_3.csv']

#Categorical-to-numeric maps
age_map = {'Young': 1, 'Prepresbyopic': 2, 'Presbyopic': 3}
spec_map = {'Myope': 1, 'Hypermetrope': 2}
ast_map = {'No': 1, 'Yes': 2}
tear_map = {'Reduced': 1, 'Normal': 2}
label_map = {'Yes': 1, 'No': 2}

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    df_train_full = pd.read_csv(ds)
    dbTraining = []
    for _, row in df_train_full.iterrows():
        dbTraining.append(row.tolist())

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    #--> add your Python code here

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    #--> add your Python code here

    run_accuracies = []

    #Loop your training and test tasks 10 times here
    for i in range (10):
        df_train = df_train_full.sample(n=len(df_train_full), replace=True, random_state=i).reset_index(drop=True)

        X = []
        Y = []
        for row in df_train.itertuples(index=False):
            r = list(row)
            X.append([
                age_map[r[0]],
                spec_map[r[1]],
                ast_map[r[2]],
                tear_map[r[3]]
            ])
            Y.append(label_map[r[4]])
        # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
        # --> addd your Python code here
        clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=i)
        clf = clf.fit(X, Y)
       #Read the test data and add this data to dbTest
       #--> add your Python code here

        correct = 0
        total = 0

        for data in dbTest:
            #Transform the features of the test instances to numbers following the same strategy done during training,
            #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
            #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
            #--> add your Python code here
            x_test = [
                age_map[data[0]],
                spec_map[data[1]],
                ast_map[data[2]],
                tear_map[data[3]]
            ]
            class_predicted = clf.predict([x_test])[0]

            #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
            #--> add your Python code here
            true_label = label_map[data[4]]
            if class_predicted == true_label:
                correct += 1
            total += 1

        acc = correct / total if total > 0 else 0.0
        run_accuracies.append(acc)

    #Find the average of this model during the 10 runs (training and test set)
    #--> add your Python code here
    avg_accuracy = sum(run_accuracies) / len(run_accuracies)

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print(f"final accuracy when training on {ds}: {avg_accuracy:.4f}")



