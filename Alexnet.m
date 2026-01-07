clc;
clear;
close all;

disp('FACE RECOGNITION USING ALEXNET - MATLAB');

%% 1. LOAD DATASET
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

%% 2. SPLIT TRAIN / VALIDATION
[imdsTrain, imdsValidation] = splitEachLabel(imds, 0.7, 'randomized');

inputSize = [227 227 3];   % AlexNet input size

augTrain = augmentedImageDatastore(inputSize, imdsTrain, ...
    'ColorPreprocessing','gray2rgb');

augValidation = augmentedImageDatastore(inputSize, imdsValidation, ...
    'ColorPreprocessing','gray2rgb');

numClasses = numel(categories(imds.Labels));

%% 3. LOAD ALEXNET & MODIFY LAYERS
net = alexnet;
layers = net.Layers;

% Replace final layers
layers(23) = fullyConnectedLayer(numClasses, ...
    'WeightLearnRateFactor',10, ...
    'BiasLearnRateFactor',10);

layers(25) = classificationLayer;

%% 4. TRAINING OPTIONS
options = trainingOptions('sgdm', ...
    'InitialLearnRate',1e-4, ...
    'MaxEpochs',15, ...
    'MiniBatchSize',32, ...
    'Shuffle','every-epoch', ...
    'ValidationData',augValidation, ...
    'ValidationFrequency',10, ...
    'Verbose',false, ...
    'Plots','training-progress');

disp('Training AlexNet...');
trainedNet = trainNetwork(augTrain, layers, options);
disp('Training completed!');

%% 5. EVALUATION
YPred = classify(trainedNet, augValidation);
YTrue = imdsValidation.Labels;

accuracy = sum(YPred == YTrue) / numel(YTrue);
fprintf('Accuracy on validation set: %.2f %%\n', accuracy*100);

figure;
confusionchart(YTrue, YPred);
title('Confusion Matrix - AlexNet Face Recognition');

%% 6. SAVE MODEL
save('Face_AlexNet_Model.mat','trainedNet');

fileInfo = dir('Face_AlexNet_Model.mat');
fprintf('Model size: %.2f MB\n', fileInfo.bytes/1024/1024);
figure;
perm = randperm(numel(imdsValidation.Files), ...
                min(20, numel(imdsValidation.Files)));
%% 7. TESTING

for i = 1:length(perm)
    idx = perm(i);

    % Read original image
    img = readimage(imdsValidation, idx);

    % Resize for AlexNet
    imgResize = imresize(img, [227 227]);

    % Predict label
    predictedLabel = classify(trainedNet, imgResize);

    % Ground truth
    trueLabel = imdsValidation.Labels(idx);

    % Display
    subplot(4,5,i);
    imshow(img);
    title({ ...
        ['Pred: ' char(predictedLabel)], ...
        ['True: ' char(trueLabel)]}, ...
        'FontSize',8);

    % Highlight wrong predictions
    if predictedLabel ~= trueLabel
        rectangle('Position',[1 1 size(img,2)-2 size(img,1)-2], ...
                  'EdgeColor','r','LineWidth',2);
    end
end

sgtitle('Face Recognition - AlexNet Predictions');

