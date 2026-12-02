%% ML-Based Fault Detection & Severity Estimation (Aerospace Rotating Machinery)
% Single file, no external functions
clear; clc; close all; rng(1);
diary('output.txt');
fs = 1000; t = 0:1/fs:1-1/fs;
fnames = {'RMS','Variance','Skewness','Kurtosis','Crest','ZCR','SpecCentroid','SpecEntropy'};

%% 1. DATA GENERATION + FEATURE EXTRACTION (all datasets in one loop)
disp('Section 1: data + features');
% config 1 = main data, config 2-8 = noise sweep, config 9 = experiments
cfgNoise = [0.3 0.1 0.3 0.6 1 1.5 2 3 0.6];
cfgN     = [300 150 150 150 150 150 150 150 200];
nCfg = numel(cfgNoise);
Fc = cell(1,nCfg); yc = cell(1,nCfg); svc = cell(1,nCfg);
imp = zeros(1,numel(t)); imp(1:100:end) = 3;     % periodic impulse train
fvec = (0:500)*fs/1000;                           % one-sided frequency axis
for j = 1:nCfg
    n = cfgN(j); nz = cfgNoise(j);
    lab = [zeros(n,1); ones(n,1)];                % 0 = healthy, 1 = faulty
    sv  = lab.*(0.2+0.8*rand(2*n,1));             % severity (0 for healthy)
    X = repmat(sin(2*pi*50*t),2*n,1) + nz*randn(2*n,numel(t)) + sv*imp;
    if j==1, sig = X; end
    % ---- features (har row = ek signal) ----
    r  = sqrt(mean(X.^2,2));                      % RMS
    v  = var(X,0,2);                              % variance
    mu = mean(X,2); sd = std(X,1,2);
    sk = mean((X-mu).^3,2)./sd.^3;                % skewness
    ku = mean((X-mu).^4,2)./sd.^4;                % kurtosis
    cf = max(abs(X),[],2)./r;                     % crest factor
    zcr = sum(abs(diff(sign(X),1,2)),2)/(2*size(X,2));
    P  = abs(fft(X,[],2)).^2; P = P(:,1:501);     % power spectrum
    pn = P./sum(P,2);
    cen = pn*fvec';                               % spectral centroid
    se  = -sum(pn.*log2(pn+eps),2)/log2(501);     % spectral entropy
    Fc{j} = [r v sk ku cf zcr cen se];
    yc{j} = lab; svc{j} = sv;
end
F = Fc{1}; y = yc{1}; sev = svc{1};

figure;
subplot(2,1,1); plot(t(1:300), sig(1,1:300)); title('Healthy');
subplot(2,1,2); plot(t(1:300), sig(end,1:300)); title('Faulty'); xlabel('Time (s)');
saveas(gcf,'fig1_signals.png');

%% 2. CLASSIFICATION (Healthy vs Faulty)
disp('Section 2: classification');
cv = cvpartition(y,'HoldOut',0.3);
Xtr = F(training(cv),:); ytr = y(training(cv));
Xte = F(test(cv),:);     yte = y(test(cv));

models = {'SVM','KNN','DecisionTree'};
m = cell(1,3);
m{1} = fitcsvm(Xtr,ytr,'KernelFunction','rbf','Standardize',true);
m{2} = fitcknn(Xtr,ytr,'NumNeighbors',5,'Standardize',true);
m{3} = fitctree(Xtr,ytr);

acc = zeros(3,1); prec = acc; rec = acc; auc = acc;
for k = 1:3
    [pred,score] = predict(m{k},Xte);
    TP = sum(pred==1 & yte==1); TN = sum(pred==0 & yte==0);
    FP = sum(pred==1 & yte==0); FN = sum(pred==0 & yte==1);
    acc(k) = (TP+TN)/(TP+TN+FP+FN);
    prec(k) = TP/max(TP+FP,1); rec(k) = TP/max(TP+FN,1);
    [~,~,~,auc(k)] = perfcurve(yte,score(:,2),1);
    if k==1
        figure; confusionchart(yte,pred); title('SVM Confusion Matrix');
        saveas(gcf,'fig2_confusion.png');
    end
end
Tclf = table(models',acc,prec,rec,auc,'VariableNames',{'Model','Accuracy','Precision','Recall','AUC'});
disp('=== CLASSIFICATION RESULTS ==='); disp(Tclf);

figure; hold on;
for k = 1:3
    [~,score] = predict(m{k},Xte);
    [fx,fy] = perfcurve(yte,score(:,2),1); plot(fx,fy,'LineWidth',1.5);
end
plot([0 1],[0 1],'k--'); legend([models {'Chance'}],'Location','southeast');
xlabel('False Positive Rate'); ylabel('True Positive Rate'); title('ROC Curves');
saveas(gcf,'fig3_roc.png');

%% 3. REGRESSION (Severity, faulty signals only)
disp('Section 3: regression');
idxF = find(y==1); Ff = F(idxF,:); sf = sev(idxF);
keep = std(Ff) > 1e-8;                 % constant features hata do
names = fnames(keep); Ff = Ff(:,keep);

cv2 = cvpartition(numel(sf),'HoldOut',0.3);
Xa = Ff(training(cv2),:); ya = sf(training(cv2));
Xb = Ff(test(cv2),:);     yb = sf(test(cv2));
mu2 = mean(Xa); sd2 = std(Xa);
Xa = (Xa-mu2)./sd2; Xb = (Xb-mu2)./sd2;
R2 = @(yt,yp) 1 - sum((yt-yp).^2)/sum((yt-mean(yt)).^2);

lm = fitlm(Xa,ya); p1 = predict(lm,Xb);
bR = ridge(ya,Xa,1,0); p2 = [ones(size(Xb,1),1) Xb]*bR;
[B,FI] = lasso(Xa,ya,'CV',5); ib = FI.IndexMinMSE; p3 = Xb*B(:,ib)+FI.Intercept(ib);

regModels = {'Linear','Ridge','Lasso'};
mseV = [mean((yb-p1).^2); mean((yb-p2).^2); mean((yb-p3).^2)];
r2V  = [R2(yb,p1); R2(yb,p2); R2(yb,p3)];
Treg = table(regModels',mseV,r2V,'VariableNames',{'Model','MSE','R2'});
disp('=== REGRESSION RESULTS (Severity) ==='); disp(Treg);

figure; bar(B(:,ib)); set(gca,'XTick',1:numel(names),'XTickLabel',names); xtickangle(45);
title('Lasso Coefficients (zero = dropped feature)'); saveas(gcf,'fig4_lasso.png');
disp('Lasso selected features:'); disp(names(B(:,ib)~=0));

figure; scatter(yb,p3,'filled'); hold on; plot([0 1],[0 1],'r--');
xlabel('Actual severity'); ylabel('Predicted'); title('Lasso: Actual vs Predicted');
saveas(gcf,'fig5_reg.png');

%% 4. K-MEANS (unsupervised) + PCA
disp('Section 4: kmeans');
Z = zscore(F);
wcss = zeros(1,8);
for k = 1:8, [~,~,s] = kmeans(Z,k,'Replicates',5); wcss(k) = sum(s); end
figure; plot(1:8,wcss,'-o'); xlabel('K'); ylabel('WCSS'); title('Elbow Method');
saveas(gcf,'fig6_elbow.png');
cl = kmeans(Z,2,'Replicates',10);
kacc = max(mean((cl-1)==y), 1-mean((cl-1)==y));
fprintf('K-means (K=2) agreement with true labels: %.2f%%\n', 100*kacc);
[~,pcs] = pca(Z);
figure; gscatter(pcs(:,1),pcs(:,2),y,'br'); title('PCA of Features (0=Healthy, 1=Faulty)');
xlabel('PC1'); ylabel('PC2'); saveas(gcf,'fig7_pca.png');

%% 5. ROBUSTNESS: Noise level vs SVM accuracy
disp('Section 5: noise robustness');
noiseStd = cfgNoise(2:8); accN = zeros(size(noiseStd));
for j = 2:8
    F2 = Fc{j}; y2 = yc{j};
    c = cvpartition(y2,'HoldOut',0.3);
    mm = fitcsvm(F2(training(c),:),y2(training(c)),'KernelFunction','rbf','Standardize',true);
    accN(j-1) = mean(predict(mm,F2(test(c),:))==y2(test(c)));
end
figure; plot(noiseStd,100*accN,'-o','LineWidth',1.5); grid on;
xlabel('Noise std'); ylabel('SVM Accuracy (%)'); title('Robustness to Noise');
saveas(gcf,'fig8_noise.png');
disp('=== NOISE vs ACCURACY ===');
disp(table(noiseStd',100*accN','VariableNames',{'NoiseStd','Accuracy'}));

%% 6. EXPERIMENTS (Contribution): what happens when we change things
disp('Section 6: experiments');
FE = Fc{9}; yE = yc{9}; sevE = svc{9};      % high noise (1.5) taaki differences dikhein
cE = cvpartition(yE,'HoldOut',0.3);
XtrE = FE(training(cE),:); ytrE = yE(training(cE));
XteE = FE(test(cE),:);     yteE = yE(test(cE));  sevTe = sevE(test(cE));

% Exp A: feature groups
groups = {'Time only',1:6; 'Freq only',7:8; 'All',1:8};
accA = zeros(3,1);
for g = 1:3
    cols = groups{g,2};
    mdl = fitcsvm(XtrE(:,cols),ytrE,'KernelFunction','rbf','Standardize',true);
    accA(g) = mean(predict(mdl,XteE(:,cols))==yteE);
end
disp('=== Exp A: Feature groups ===');
disp(table(groups(:,1),100*accA,'VariableNames',{'Features','Accuracy'}));

% Exp B: SVM kernel
kern = {'linear','rbf','polynomial'}; accB = zeros(3,1);
for k = 1:3
    mdl = fitcsvm(XtrE,ytrE,'KernelFunction',kern{k},'Standardize',true);
    accB(k) = mean(predict(mdl,XteE)==yteE);
end
disp('=== Exp B: SVM kernel ===');
disp(table(kern',100*accB,'VariableNames',{'Kernel','Accuracy'}));

% Exp C: KNN K value
kv = [1 3 5 11 21 51]; accC = zeros(size(kv));
for j = 1:numel(kv)
    mdl = fitcknn(XtrE,ytrE,'NumNeighbors',kv(j),'Standardize',true);
    accC(j) = mean(predict(mdl,XteE)==yteE);
end
disp('=== Exp C: KNN K value ===');
disp(table(kv',100*accC','VariableNames',{'K','Accuracy'}));

% Exp D: training size
nv = [10 20 40 80 160 280]; accD = zeros(size(nv));
i0 = find(ytrE==0); i1 = find(ytrE==1);
for j = 1:numel(nv)
    mm = min([nv(j)/2, numel(i0), numel(i1)]);
    sel = [i0(randperm(numel(i0),mm)); i1(randperm(numel(i1),mm))];
    mdl = fitcsvm(XtrE(sel,:),ytrE(sel),'KernelFunction','rbf','Standardize',true);
    accD(j) = mean(predict(mdl,XteE)==yteE);
end
disp('=== Exp D: Training size ===');
disp(table(nv',100*accD','VariableNames',{'TrainSamples','Accuracy'}));

% Exp E: detection rate vs fault severity
mdl = fitcsvm(XtrE,ytrE,'KernelFunction','rbf','Standardize',true);
pe = predict(mdl,XteE);
edges = [0.2 0.4 0.6 0.8 1.0]; detE = zeros(1,4);
for b = 1:4
    ix = yteE==1 & sevTe>=edges(b) & sevTe<=edges(b+1);
    detE(b) = mean(pe(ix)==1);
end
disp('=== Exp E: Detection rate vs severity ===');
disp(table({'0.2-0.4';'0.4-0.6';'0.6-0.8';'0.8-1.0'},100*detE','VariableNames',{'Severity','DetectionRate'}));

figure('Position',[100 100 900 650]);
subplot(2,3,1); bar(100*accA); set(gca,'XTickLabel',groups(:,1)); title('A: Feature groups'); ylabel('Acc %');
subplot(2,3,2); bar(100*accB); set(gca,'XTickLabel',kern); title('B: SVM kernel');
subplot(2,3,3); plot(kv,100*accC,'-o'); title('C: KNN K'); xlabel('K');
subplot(2,3,4); plot(nv,100*accD,'-o'); title('D: Training size'); xlabel('Samples'); ylabel('Acc %');
subplot(2,3,5); bar(100*detE); set(gca,'XTickLabel',{'.2-.4','.4-.6','.6-.8','.8-1'}); title('E: Detection vs severity'); xlabel('Severity');
saveas(gcf,'fig9_experiments.png');

disp('DONE. Saari figures aur output.txt folder me save ho gayi.');
diary off;