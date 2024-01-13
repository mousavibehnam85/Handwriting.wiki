 #############1- Supervised Learning
 ############# A) Neural Networks
# (SVC) is a type of supervised machine learning algorithm that is used for classification tasks. It belongs to the family of Support Vector Machines (SVM) and is implemented in scikit-learn using the SVC class
    from sklearn import datasets    #datasets of sklearn are consistant data usually used for machine learning
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    import numpy as np
    from sklearn import svm


    #load the datasets
    digits = datasets.load_digits() # this is already saved handwriting images used for machine learning practice

    #normalize the images to have values between 0 and 1
    #Flatten the images as SVM.Expects 1D array of features
    # For example if you have 2 images of 8*8 it turns it to a matrix with 2 raws and 64 columns
    X = np.array(digits.images).reshape(len(digits.images), -1)/8.0
    y = digits.target


    # Splitting the data into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state = 42)

    # Standarizing by removing the mean and scaling to unit variance
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    ### You don't fit on the test data because test data should not be considered in the mathematical computation
    #here fit_transform removes the average and scales the variance..... preprocessing for neural network could be what it does


    #creat a svm classifier
    clf = svm.SVC(kernel='rbf', C=1.0, gamma=0.01)

    #Train the model
    clf.fit(X_train, y_train)


    #evaluate the model

    accuracy = clf.score(X_test, y_test)
    print(f"Accuracy:{accuracy: .4f}")

<img width="1130" alt="Screen Shot 2024-01-12 at 7 44 42 PM" src="https://github.com/mousavibehnam85/Handwriting/assets/154640858/c195caf1-6c01-46f9-9b7f-c18c21e088af">


    # Display few test images with prediction
    import matplotlib.pyplot as plt

    def display_image_and_prediction(index):
    #imshow is for showing the matice visually
    #bicubic is a better visualizing way than using nearest in imshow()
    plt.imshow(X_test[index].reshape(8, 8), cmap=plt.cm.gray_r, interpolation = 'bicubic')
    predicted_label = y_test[index]#clf.predict([X_test[index]])[0]
    #the [0] extract the first and in this case the only element of the prediction
    plt.title(f'predicted = {predicted_label}')
    plt.show()

    for i in range(4):
    display_image_and_prediction(i)

<img width="587" alt="Screen Shot 2024-01-12 at 7 48 10 PM" src="https://github.com/mousavibehnam85/Handwriting/assets/154640858/b5e13d39-781c-4827-9a7f-8bcd1277615d">
