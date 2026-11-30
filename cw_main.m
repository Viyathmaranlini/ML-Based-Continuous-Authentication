%% PUSL3123 AI and Machine Learning - Referrals Coursework
%  Acceleration-based user authentication with a feed-forward neural network.
%
%  Task 1  descriptive statistics (inter- vs intra-user variance)
%  Task 2  baseline patternnet across feature sets and day conditions
%  Task 3  optimization (architecture, training function, feature selection, PCA)
%
%  Run from this folder:  >> cw_main
%
%  Requires: Deep Learning Toolbox, Statistics and Machine Learning Toolbox.

clear; clc; close all;
warning('off', 'all');

scriptDir = fileparts(mfilename('fullpath'));
cd(scriptDir);
dataDir = fullfile(scriptDir, 'CW_Data');
outDir  = fullfile(scriptDir, 'results');
if ~isfolder(outDir), mkdir(outDir); end

featSets  = {'FreqD', 'TimeD', 'TimeD_FreqD'};
nRepeat   = 10;          % repeats per configuration (small dataset -> average)
trainFrac = 0.70;        % same-day protocol: 70% train / 30% test

diary(fullfile(outDir, 'cw_log.txt')); diary on;
fprintf('=== PUSL3123 coursework pipeline ===\n');
fprintf('Run started: %s\n\n', datestr(now));


% TASK 1: descriptive statistics
fprintf('--- Task 1: descriptive statistics ---\n');
statsTable = table();

for s = 1:numel(featSets)
    fs = featSets{s};
    [Xf, yf] = cw_load(dataDir, fs, 'FDay');
    [Xm, ym] = cw_load(dataDir, fs, 'MDay');

    [Ff, interF, intraF] = cw_fisher(Xf, yf);
    [Fm, ~, ~]           = cw_fisher(Xm, ym);

    fprintf('\n%s  (%d samples x %d features)\n', fs, size(Xf,1), size(Xf,2));
    fprintf('  feature value range      : [%.3f, %.3f]\n', min(Xf(:)), max(Xf(:)));
    fprintf('  mean intra-user variance : %.4f\n', mean(intraF));
    fprintf('  mean inter-user variance : %.4f\n', mean(interF));
    fprintf('  mean Fisher ratio (FDay) : %.4f\n', mean(Ff));
    fprintf('  mean Fisher ratio (MDay) : %.4f\n', mean(Fm));
    fprintf('  features with F > 1      : %d of %d\n', sum(Ff > 1), numel(Ff));

    statsTable = [statsTable; table({fs}, size(Xf,2), mean(intraF), mean(interF), ...
        mean(Ff), mean(Fm), sum(Ff>1), ...
        'VariableNames', {'FeatureSet','NF','IntraVar','InterVar', ...
                          'FisherFDay','FisherMDay','NumDiscriminative'})]; %#ok<AGROW>

    % Fisher ratio profile
    figure('Visible','off');
    bar(Ff); xlabel('Feature index'); ylabel('Fisher ratio (inter/intra)');
    title(sprintf('%s - per-feature discriminability (FDay)', strrep(fs,'_','\_')));
    yline(1, 'r--', 'F = 1');
    saveas(gcf, fullfile(outDir, sprintf('fisher_%s.png', fs))); close;

    % Raw feature scale - motivates normalization
    figure('Visible','off');
    boxplot(Xf(:, 1:min(20,size(Xf,2))));
    xlabel('Feature index'); ylabel('Raw value');
    title(sprintf('%s - raw scale of first 20 features', strrep(fs,'_','\_')));
    saveas(gcf, fullfile(outDir, sprintf('scale_%s.png', fs))); close;
end

writetable(statsTable, fullfile(outDir, 'task1_descriptive_stats.csv'));
disp(statsTable);



% TASK 2: baseline
fprintf('\n--- Task 2: baseline patternnet(10), trainscg ---\n');
baseCfg = struct('hidden', 10, 'trainFcn', 'trainscg');
baseline = table();

for s = 1:numel(featSets)
    fs = featSets{s};

    [Xf, yf] = cw_load(dataDir, fs, 'FDay');
    [Xm, ym] = cw_load(dataDir, fs, 'MDay');

   
    accA = zeros(nRepeat,1);
    accB = zeros(nRepeat,1);
    eerA = zeros(nRepeat,1);
    eerB = zeros(nRepeat,1);
    lastRes = [];  lastVer = [];
    perUserAccAll = zeros(nRepeat, 10);   
    perUserEERAll = zeros(nRepeat, 10);  
    for r = 1:nRepeat
        [tr, te] = cw_split(yf, trainFrac, r);
        cfg = baseCfg; cfg.seed = r;

        resA = cw_run(Xf(tr,:), yf(tr), Xf(te,:), yf(te), cfg);   % same-day
        resB = cw_run(Xf(tr,:), yf(tr), Xm,       ym,     cfg);   % cross-day

        accA(r) = resA.acc;
        accB(r) = resB.acc;

        % Verification view of the same trained networks
        verA = cw_verify(resA.scores, yf(te));
        verB = cw_verify(resB.scores, ym);
        eerA(r) = verA.EER;
        eerB(r) = verB.EER;

        perUserAccAll(r,:) = 100 * resB.perUser(:)';    
        perUserEERAll(r,:) = 100 * verB.perUserEER(:)';

        lastRes = resB;  lastVer = verB;
    end

    fprintf(['%-14s  ID acc: same-day %.2f%% +/- %.2f  cross-day %.2f%% +/- %.2f  drop %.2f pp\n' ...
             '%-14s  EER   : same-day %.2f%%          cross-day %.2f%%\n'], ...
        fs, 100*mean(accA), 100*std(accA), 100*mean(accB), 100*std(accB), ...
        100*(mean(accA)-mean(accB)), '', 100*mean(eerA), 100*mean(eerB));

    baseline = [baseline; table({fs}, 100*mean(accA), 100*std(accA), ...
        100*mean(accB), 100*std(accB), 100*(mean(accA)-mean(accB)), ...
        100*mean(eerA), 100*mean(eerB), ...
        'VariableNames', {'FeatureSet','SameDayAcc','SameDayStd', ...
                          'CrossDayAcc','CrossDayStd','DropPP', ...
                          'SameDayEER','CrossDayEER'})]; %#ok<AGROW>

    % Confusion matrix for the cross-day case (the harder, more honest one)
    figure('Visible','off');
    confusionchart(lastRes.conf, 1:10);
    title(sprintf('%s - cross-day confusion', strrep(fs,'_','\_')));
    saveas(gcf, fullfile(outDir, sprintf('confusion_crossday_%s.png', fs))); close;

    % FAR / FRR curves with the EER crossing point
    figure('Visible','off');
    plot(lastVer.thr, 100*lastVer.FAR, 'LineWidth', 1.4); hold on;
    plot(lastVer.thr, 100*lastVer.FRR, 'LineWidth', 1.4);
    yline(100*lastVer.EER, 'k--');
    xlabel('Decision threshold'); ylabel('Error rate (%)');
    legend('FAR', 'FRR', sprintf('EER = %.2f%%', 100*lastVer.EER));
    title(sprintf('%s - cross-day FAR/FRR', strrep(fs,'_','\_'))); grid on;
    saveas(gcf, fullfile(outDir, sprintf('roc_crossday_%s.png', fs))); close;


% TimeD (best set) 
if strcmp(fs, 'TimeD')
    perUserT = table((1:10)', mean(perUserAccAll)', mean(perUserEERAll)', ...
        'VariableNames', {'User','CrossDayAcc','CrossDayEER'});
    writetable(perUserT, fullfile(outDir, 'task2_per_user.csv'));
    disp('Per-user cross-day (TimeD, 10-run mean):');
    disp(perUserT);
end
end
writetable(baseline, fullfile(outDir, 'task2_baseline.csv'));
disp(baseline);



%  TASK 3: optimization
[~, bestSetIdx] = max(baseline.CrossDayAcc);
fs = baseline.FeatureSet{bestSetIdx};
fprintf('\n--- Task 3: optimisation (feature set: %s, best cross-day baseline) ---\n', fs);
[Xf, yf] = cw_load(dataDir, fs, 'FDay');
[Xm, ym] = cw_load(dataDir, fs, 'MDay');
nF = size(Xf, 2);         % feature count of the chosen set (43, 88 or 131)

% NESTED SELECTION PROTOCOL 

SPLIT_SEED = 20260728;
[selIdx, tstIdx] = cw_split(ym, 0.5, SPLIT_SEED);
XmSel = Xm(selIdx,:);  ymSel = ym(selIdx);
XmTst = Xm(tstIdx,:);  ymTst = ym(tstIdx);
fprintf('  selection half: %d samples | untouched test half: %d samples\n', ...
        numel(selIdx), numel(tstIdx));

% Sweeps score against the SELECTION half only.
evalCfg = @(cfg) deal_eval(Xf, yf, XmSel, ymSel, cfg, nRepeat);


fprintf('  (configurations are selected by minimising EER, the authentication metric)\n');

% 3a. hidden layer size 
hiddenList = [5 10 20 30 50 75 100];
optHidden = table();
for h = hiddenList
    cfg = struct('hidden', h, 'trainFcn', 'trainscg');
    [amu, asd, emu, esd] = evalCfg(cfg);
    fprintf('  hidden=%-4d  acc %.2f%% +/- %.2f   EER %.2f%% +/- %.2f\n', ...
            h, 100*amu, 100*asd, 100*emu, 100*esd);
    optHidden = [optHidden; table(h, 100*amu, 100*asd, 100*emu, 100*esd, ...
        'VariableNames', {'Hidden','Acc','Std','EER','EERStd'})]; %#ok<AGROW>
end
writetable(optHidden, fullfile(outDir, 'task3_hidden.csv'));

figure('Visible','off');
yyaxis left;
errorbar(optHidden.Hidden, optHidden.Acc, optHidden.Std, '-o', 'LineWidth', 1.4);
ylabel('Cross-day accuracy (%)');
yyaxis right;
errorbar(optHidden.Hidden, optHidden.EER, optHidden.EERStd, '-s', 'LineWidth', 1.4);
ylabel('EER (%)');
xlabel('Hidden neurons'); grid on;
title('Effect of hidden layer size');
saveas(gcf, fullfile(outDir, 'opt_hidden.png')); close;


[bestEer, bi] = min(optHidden.EER);
bestHidden = optHidden.Hidden(bi);
fprintf('  -> selected hidden = %d (EER %.2f%% +/- %.2f, acc %.2f%%)\n', ...
        bestHidden, bestEer, optHidden.EERStd(bi), optHidden.Acc(bi));


% 3b. training function 
% (i) controlled comparison at a small fixed architecture 
fcnHidden = min(bestHidden, 20);
fprintf('  (i) controlled solver comparison at hidden = %d\n', fcnHidden);

fcnList = {'trainscg', 'trainlm', 'trainbr', 'traingdx'};
optFcn = table();
for k = 1:numel(fcnList)
    cfg = struct('hidden', fcnHidden, 'trainFcn', fcnList{k});
    [amu, asd, emu, esd] = evalCfg(cfg);
    fprintf('      %-9s   acc %.2f%% +/- %.2f   EER %.2f%%\n', ...
            fcnList{k}, 100*amu, 100*asd, 100*emu);
    optFcn = [optFcn; table(fcnList(k), fcnHidden, 100*amu, 100*asd, 100*emu, 100*esd, ...
        'VariableNames', {'TrainFcn','Hidden','Acc','Std','EER','EERStd'})]; %#ok<AGROW>
end 
writetable(optFcn, fullfile(outDir, 'task3_trainfcn.csv'));


% (ii) comparison at the selected architecture
% Weight count for a single hidden layer: nIn*nH + nH + nH*nOut + nOut.
nWeights = nF*bestHidden + bestHidden + bestHidden*10 + 10;
LM_WEIGHT_LIMIT = 3000;    % beyond this an LM Hessian is impractical here 

if nWeights > LM_WEIGHT_LIMIT
    fcnListSel = {'trainscg', 'traingdx'};
    fprintf(['  (ii) at hidden = %d the network has %d weights; trainlm and ' ...
             'trainbr excluded\n       (LM Hessian is %dx%d - impractical). ' ...
             'This scaling limit is itself a finding.\n'], ...
             bestHidden, nWeights, nWeights, nWeights);
else
    fcnListSel = fcnList;
    fprintf('  (ii) solver comparison at the selected hidden = %d\n', bestHidden);
end

optFcnSel = table();
for k = 1:numel(fcnListSel)
    cfg = struct('hidden', bestHidden, 'trainFcn', fcnListSel{k});
    [amu, asd, emu, esd] = evalCfg(cfg);
    fprintf('      %-9s   acc %.2f%% +/- %.2f   EER %.2f%%\n', ...
            fcnListSel{k}, 100*amu, 100*asd, 100*emu);
    optFcnSel = [optFcnSel; table(fcnListSel(k), bestHidden, 100*amu, 100*asd, 100*emu, 100*esd, ...
        'VariableNames', {'TrainFcn','Hidden','Acc','Std','EER','EERStd'})]; %#ok<AGROW>
end
writetable(optFcnSel, fullfile(outDir, 'task3_trainfcn_selected.csv'));

[~, bi] = min(optFcnSel.EER);
bestFcn = optFcnSel.TrainFcn{bi};
fprintf('  -> best solver at hidden = %d: %s (EER %.2f%%)\n', ...
        bestHidden, bestFcn, optFcnSel.EER(bi));


% best (architecture, solver) pair across EVERYTHING measured 
pairs = [ table(optHidden.Hidden,  repmat({'trainscg'}, height(optHidden), 1), ...
                optHidden.Acc,     optHidden.EER, ...
                'VariableNames', {'Hidden','TrainFcn','Acc','EER'})
          table(optFcn.Hidden,     optFcn.TrainFcn, ...
                optFcn.Acc,        optFcn.EER, ...
                'VariableNames', {'Hidden','TrainFcn','Acc','EER'})
          table(optFcnSel.Hidden,  optFcnSel.TrainFcn, ...
                optFcnSel.Acc,     optFcnSel.EER, ...
                'VariableNames', {'Hidden','TrainFcn','Acc','EER'}) ];
writetable(pairs, fullfile(outDir, 'task3_all_pairs.csv'));

[~, pbi]   = min(pairs.EER);
baseHidden = pairs.Hidden(pbi);
baseFcn    = pairs.TrainFcn{pbi};
fprintf(['  -> BASE PAIR across all %d measured combinations: %s at hidden=%d ' ...
         '(EER %.2f%%, acc %.2f%%)\n'], height(pairs), baseFcn, baseHidden, ...
         pairs.EER(pbi), pairs.Acc(pbi));
fprintf('     feature selection, PCA and fusion below all run on this pair.\n');


% 3c. Fisher-ranked feature selection 
Frank = cw_fisher(Xf, yf);
[~, order] = sort(Frank, 'descend');

% Subset sizes must adapt to the feature set chosen above (43, 88 or 131),
% otherwise the index range overruns the smaller sets.
kList = unique([10 20 30 50 80 round(0.9*nF) nF]);
kList = kList(kList >= 1 & kList <= nF);
optFeat = table();
for k = kList
    cfg = struct('hidden', baseHidden, 'trainFcn', baseFcn, 'featIdx', order(1:k));
    [amu, asd, emu, esd] = evalCfg(cfg);
    fprintf('  top-%-4d feats  acc %.2f%% +/- %.2f   EER %.2f%%\n', ...
            k, 100*amu, 100*asd, 100*emu);
    optFeat = [optFeat; table(k, 100*amu, 100*asd, 100*emu, 100*esd, ...
        'VariableNames', {'NumFeatures','Acc','Std','EER','EERStd'})]; 
end
writetable(optFeat, fullfile(outDir, 'task3_featsel.csv'));

figure('Visible','off');
yyaxis left;
errorbar(optFeat.NumFeatures, optFeat.Acc, optFeat.Std, '-o', 'LineWidth', 1.4);
ylabel('Cross-day accuracy (%)');
yyaxis right;
errorbar(optFeat.NumFeatures, optFeat.EER, optFeat.EERStd, '-s', 'LineWidth', 1.4);
ylabel('EER (%)');
xlabel('Number of Fisher-ranked features'); grid on;
title('Effect of feature selection');
saveas(gcf, fullfile(outDir, 'opt_featsel.png')); close;

[~, bi] = min(optFeat.EER);
bestK = optFeat.NumFeatures(bi);


% 3d. PCA 
pcaList = [80 90 95 99];
optPca = table();
for v = pcaList
    cfg = struct('hidden', baseHidden, 'trainFcn', baseFcn, 'pcaVar', v);
    [amu, asd, emu, esd] = evalCfg(cfg);
    fprintf('  PCA %d%% var    acc %.2f%% +/- %.2f   EER %.2f%%\n', ...
            v, 100*amu, 100*asd, 100*emu);
    optPca = [optPca; table(v, 100*amu, 100*asd, 100*emu, 100*esd, ...
        'VariableNames', {'VarRetained','Acc','Std','EER','EERStd'})]; %#ok<AGROW>
end
writetable(optPca, fullfile(outDir, 'task3_pca.csv'));


% 3e. score-level fusion of the time and frequency domains 
fprintf('\n  Score-level fusion (TimeD + FreqD):\n');
fuseCfg = struct('hidden', baseHidden, 'trainFcn', baseFcn);
accFuseSum = zeros(nRepeat,1); accFuseWgt = zeros(nRepeat,1);
eerFuseSum = zeros(nRepeat,1); eerFuseWgt = zeros(nRepeat,1);
soloAcc = zeros(nRepeat,2);
for r = 1:nRepeat
    fr = cw_fusion(dataDir, {'TimeD','FreqD'}, fuseCfg, r, selIdx);
    accFuseSum(r) = fr.accSum;      eerFuseSum(r) = fr.eerSum;
    accFuseWgt(r) = fr.accWeighted; eerFuseWgt(r) = fr.eerWeighted;
    soloAcc(r,:)  = fr.accSolo;
end
fprintf('    TimeD alone      %.2f%%\n', 100*mean(soloAcc(:,1)));
fprintf('    FreqD alone      %.2f%%\n', 100*mean(soloAcc(:,2)));
fprintf('    fusion (sum)     %.2f%% +/- %.2f   EER %.2f%%\n', ...
        100*mean(accFuseSum), 100*std(accFuseSum), 100*mean(eerFuseSum));
fprintf('    fusion (weighted)%.2f%% +/- %.2f   EER %.2f%%\n', ...
        100*mean(accFuseWgt), 100*std(accFuseWgt), 100*mean(eerFuseWgt));

fusion = table({'sum';'weighted'}, ...
    [100*mean(accFuseSum); 100*mean(accFuseWgt)], ...
    [100*std(accFuseSum);  100*std(accFuseWgt)], ...
    [100*mean(eerFuseSum); 100*mean(eerFuseWgt)], ...
    'VariableNames', {'Rule','Acc','Std','EER'});
writetable(fusion, fullfile(outDir, 'task3_fusion.csv'));

% 3f. best combined configuration 
fprintf('\n--- Final optimised configuration ---\n');


[~, pi_] = min(optPca.EER);
candA = struct('hidden', baseHidden, 'trainFcn', baseFcn, 'featIdx', order(1:bestK));
candB = struct('hidden', baseHidden, 'trainFcn', baseFcn, 'pcaVar', optPca.VarRetained(pi_));

[muA, sdA, eerA, ~] = evalCfg(candA);
[muB, sdB, eerB, ~] = evalCfg(candB);
fprintf('  candidate A (top-%d Fisher features): acc %.2f%% +/- %.2f  EER %.2f%%\n', ...
        bestK, 100*muA, 100*sdA, 100*eerA);
fprintf('  candidate B (PCA %d%% variance)      : acc %.2f%% +/- %.2f  EER %.2f%%\n', ...
        optPca.VarRetained(pi_), 100*muB, 100*sdB, 100*eerB);

% Candidate C: the fusion rule with the lower EER.
if mean(eerFuseWgt) < mean(eerFuseSum)
    muC = mean(accFuseWgt); sdC = std(accFuseWgt); eerC = mean(eerFuseWgt);
    descC = 'score fusion (weighted)';
else
    muC = mean(accFuseSum); sdC = std(accFuseSum); eerC = mean(eerFuseSum);
    descC = 'score fusion (sum rule)';
end
fprintf('  candidate C (%s): acc %.2f%% +/- %.2f  EER %.2f%%\n', ...
        descC, 100*muC, 100*sdC, 100*eerC);

% Candidate D: the winning architecture/solver pair with NO Dimensionality
candD = struct('hidden', baseHidden, 'trainFcn', baseFcn);
descD = sprintf('%s at hidden=%d, all %d features', baseFcn, baseHidden, nF);
[muD, sdD, eerD, ~] = evalCfg(candD);
fprintf('  candidate D (%s): acc %.2f%% +/- %.2f  EER %.2f%%\n', ...
        descD, 100*muD, 100*sdD, 100*eerD);


allEer = [eerA, eerB, eerC, eerD];
allAcc = [muA,  muB,  muC,  muD];
[eerSel, which] = min(allEer);
[~, whichByAcc] = max(allAcc);
muSel = allAcc(which);
cn = {'A (Fisher selection)','B (PCA)','C (fusion)','D (no reduction)'};
if whichByAcc ~= which
    fprintf(['  NOTE: selecting by accuracy would have chosen candidate %s, but by\n' ...
             '        EER it is candidate %s. The two criteria disagree - discuss this.\n'], ...
             cn{whichByAcc}, cn{which});
end

isFusion = (which == 3);
if isFusion
    finalDesc = descC;
    finalCfg  = struct('hidden', baseHidden, 'trainFcn', baseFcn, 'fusion', descC);
elseif which == 2
    finalCfg = candB; finalDesc = sprintf('PCA %d%%', optPca.VarRetained(pi_));
elseif which == 4
    finalCfg = candD; finalDesc = descD;
else
    finalCfg = candA; finalDesc = sprintf('top-%d features', bestK);
end
fprintf('  -> selected on the selection half: %s (EER %.2f%%, acc %.2f%%)\n', ...
        finalDesc, 100*eerSel, 100*muSel);


%  HELD-OUT TEST: the only time the test half is used.
fprintf('\n--- Held-out test half (never used for selection) ---\n');

baseCfgFinal = struct('hidden', 10, 'trainFcn', 'trainscg');

accB0 = zeros(nRepeat,1); eerB0 = zeros(nRepeat,1);
accF1 = zeros(nRepeat,1); eerF1 = zeros(nRepeat,1);
for r = 1:nRepeat
    [trI, ~] = cw_split(yf, 0.70, r);

    % baseline
    c0 = baseCfgFinal; c0.seed = r;
    r0 = cw_run(Xf(trI,:), yf(trI), XmTst, ymTst, c0);
    accB0(r) = r0.acc;
    v0 = cw_verify(r0.scores, ymTst);
    eerB0(r) = v0.EER;

    % optimized
    if isFusion
        fr = cw_fusion(dataDir, {'TimeD','FreqD'}, ...
                       struct('hidden',baseHidden,'trainFcn',baseFcn), r, tstIdx);
        if strcmp(descC, 'score fusion (weighted)')
            accF1(r) = fr.accWeighted; eerF1(r) = fr.eerWeighted;
        else
            accF1(r) = fr.accSum;      eerF1(r) = fr.eerSum;
        end
    else
        c1 = finalCfg; c1.seed = r;
        r1 = cw_run(Xf(trI,:), yf(trI), XmTst, ymTst, c1);
        accF1(r) = r1.acc;
        v1 = cw_verify(r1.scores, ymTst);
        eerF1(r) = v1.EER;
    end
end

fprintf('\n  BASELINE : hidden=10, trainscg, all features\n');
fprintf('    accuracy %6.2f%% +/- %.2f    EER %5.2f%%\n', ...
        100*mean(accB0), 100*std(accB0), 100*mean(eerB0));
fprintf('  OPTIMISED: hidden=%d, trainFcn=%s, %s\n', ...
        finalCfg.hidden, finalCfg.trainFcn, finalDesc);
fprintf('    accuracy %6.2f%% +/- %.2f    EER %5.2f%%\n', ...
        100*mean(accF1), 100*std(accF1), 100*mean(eerF1));
fprintf('  CHANGE   : accuracy %+.2f pp    EER %+.2f pp\n', ...
        100*(mean(accF1)-mean(accB0)), 100*(mean(eerF1)-mean(eerB0)));


sigWords = {'NOT significant', 'significant'};
[hSig,    pSig]    = ttest(accF1, accB0);
[hSigEer, pSigEer] = ttest(eerF1, eerB0);
fprintf('  paired t-test on accuracy: p = %.4f (%s at alpha = 0.05)\n', ...
        pSig, sigWords{hSig + 1});
fprintf('  paired t-test on EER     : p = %.4f (%s at alpha = 0.05)\n', ...
        pSigEer, sigWords{hSigEer + 1});

heldout = table({'baseline';'optimised'}, ...
    [100*mean(accB0); 100*mean(accF1)], ...
    [100*std(accB0);  100*std(accF1)], ...
    [100*mean(eerB0); 100*mean(eerF1)], ...
    'VariableNames', {'Config','Acc','Std','EER'});
writetable(heldout, fullfile(outDir, 'task3_heldout_test.csv'));

save(fullfile(outDir, 'cw_results.mat'), 'statsTable', 'baseline', ...
     'optHidden', 'optFcn', 'optFcnSel', 'optFeat', 'optPca', 'fusion', ...
     'finalCfg', 'heldout', 'pSig', 'pSigEer', 'pairs');

fprintf('\nAll results and figures written to %s\n', outDir);
diary off;


function [accMu, accSd, eerMu, eerSd] = deal_eval(Xf, yf, Xm, ym, cfg, nRepeat)

    acc = zeros(nRepeat,1);
    eer = zeros(nRepeat,1);
    for r = 1:nRepeat
        c = cfg; c.seed = r;
        [tr, ~] = cw_split(yf, 0.70, r);
        res = cw_run(Xf(tr,:), yf(tr), Xm, ym, c);
        acc(r) = res.acc;
        v      = cw_verify(res.scores, ym);
        eer(r) = v.EER;
    end
    accMu = mean(acc);  accSd = std(acc);
    eerMu = mean(eer);  eerSd = std(eer);
end
