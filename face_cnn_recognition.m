clc;
clear;
close all;

disp('FACE RECOGNITION USING CNN - MATLAB');
datasetPath = 'FaceDataset';

imds = imageDatastore(datasetPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

labelCount = countEachLabel(imds)
figure;
perm = randperm(numel(imds.Files), min(20,numel(imds.Files)));
for i = 1:length(perm)
    subplot(4,5,i);
    imshow(imds.Files{perm(i)});
end
img = readimage(imds,1);
size(img)
[imdsTrain, imdsValidation] = splitEachLabel(imds, 0.7, 'randomized');
inputSize = [300 300 3];

augTrain = augmentedImageDatastore(inputSize, imdsTrain, ...
    'ColorPreprocessing', 'gray2rgb');
augValidation = augmentedImageDatastore(inputSize, imdsValidation, ...
    'ColorPreprocessing', 'gray2rgb');
numClasses = numel(categories(imds.Labels));

layers = [
    imageInputLayer([300 300 3])

    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,64,'Padding','same')
    batchNormalizationLayer
    reluLayer

    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer];
options = trainingOptions('adam', ...
    'InitialLearnRate',1e-4, ...
    'MaxEpochs',15, ...
    'MiniBatchSize',4, ...
    'Shuffle','every-epoch', ...
    'ValidationData',augValidation, ...
    'ValidationFrequency',10, ...
    'Verbose',false, ...
    'Plots','training-progress');
disp('Training CNN...');
net = trainNetwork(augTrain, layers, options);
disp('Training completed!');
YPred = classify(net, augValidation);
YTrue = imdsValidation.Labels;

accuracy = sum(YPred == YTrue) / numel(YTrue);
fprintf('Accuracy on validation set: %.2f %%\n', accuracy*100);
figure;
confusionchart(YTrue, YPred);
title('Confusion Matrix - Face Recognition');
save('FaceCNN_Model.mat','net');

fileInfo = dir('FaceCNN_Model.mat');
fprintf('Model size: %.2f MB\n', fileInfo.bytes/1024/1024);