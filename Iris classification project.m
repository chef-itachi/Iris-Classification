url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data';
filename = websave('iris.csv',url);

opts = detectImportOptions('iris.csv','NumVariables',5);
opts.VariableNames = {'f1','f2','f3','f4','label'};
opts.VariableTypes = {'double','double','double','double','string'};
opts.Delimiter = ',';

data = readtable('iris.csv',opts);
X = data{:,1:4};
labels = data.label;

u = unique(labels);
y = zeros(length(labels),1);
for i = 1:length(u)
    y(strcmp(labels,u{i})) = i;
end

N = length(y);
rng(1)
idx = randperm(N);
Ntrain = round(0.75*N);
trainIdx = idx(1:Ntrain);
testIdx = idx(Ntrain+1:end);

X_train = X(trainIdx,:);
y_train = y(trainIdx);
X_test = X(testIdx,:);
y_test = y(testIdx);

nTest = size(X_test,1);
nTrain = size(X_train,1);
D = zeros(nTest,nTrain);
for i = 1:nTest
    for j = 1:nTrain
        diff = X_test(i,:) - X_train(j,:);
        D(i,j) = sqrt(sum(diff.^2));
    end
end

[~,nn] = min(D,[],2);
y_pred = y_train(nn);
accuracy = sum(y_pred == y_test)/numel(y_test);

cm = zeros(3);
for i = 1:length(y_test)
    cm(y_test(i),y_pred(i)) = cm(y_test(i),y_pred(i)) + 1;
end

figure;
imagesc(cm);
colormap('parula');
colorbar;
title('Confusion Matrix');
xlabel('Predicted Class');
ylabel('Actual Class');
xticks([1 2 3]);
yticks([1 2 3]);
xticklabels({'Setosa','Versicolor','Virginica'});
yticklabels({'Setosa','Versicolor','Virginica'});
axis equal tight;
for r = 1:3
    for c = 1:3
        text(c, r, num2str(cm(r,c)), 'Color','k', 'FontSize',12, 'HorizontalAlignment','center', 'FontWeight','bold');
    end
end

class_acc = zeros(3,1);
for c = 1:3
    idxc = find(y_test == c);
    class_acc(c) = sum(y_pred(idxc) == c)/length(idxc);
end

figure;
bar(class_acc);
xticklabels({'Setosa','Versicolor','Virginica'});
ylabel('Accuracy');
xlabel('Class');
title('Class-wise Accuracy');
ylim([0 1]);

figure;
bar(accuracy);
ylim([0 1]);
title('Overall Accuracy');
ylabel('Accuracy');
xlabel('Model');

mu = mean(X,1);
X_centered = X - mu;
covX = cov(X_centered);
[V,~] = eig(covX);
W = fliplr(V(:,1:2));
X_pca = X_centered * W;

figure;
hold on;
scatter(X_pca(y==1,1), X_pca(y==1,2), 60, 'r', 'filled');
scatter(X_pca(y==2,1), X_pca(y==2,2), 60, 'g', 'filled');
scatter(X_pca(y==3,1), X_pca(y==3,2), 60, 'b', 'filled');
title('PCA Scatter Plot of Iris Dataset');
xlabel('Principal Component 1');
ylabel('Principal Component 2');
legend('Setosa','Versicolor','Virginica');
hold off;

figure;
imagesc(D);
colorbar;
title('Distance Matrix: Test Samples vs Train Samples');
xlabel('Train Sample Index');
ylabel('Test Sample Index');

figure;
subplot(2,2,1);
histogram(X(:,1));
title('Feature Distribution: Sepal Length');
xlabel('Sepal Length (cm)');
ylabel('Frequency');

subplot(2,2,2);
histogram(X(:,2));
title('Feature Distribution: Sepal Width');
xlabel('Sepal Width (cm)');
ylabel('Frequency');

subplot(2,2,3);
histogram(X(:,3));
title('Feature Distribution: Petal Length');
xlabel('Petal Length (cm)');
ylabel('Frequency');

subplot(2,2,4);
histogram(X(:,4));
title('Feature Distribution: Petal Width');
xlabel('Petal Width (cm)');
ylabel('Frequency');
