%% ACT Training Loss - Bimanual SO-101 Robot Handoff
% Plots the training loss of the ACT policy and prints a short summary.
%
% Data: losses.csv (saved from the Colab training log, one row every 200 steps)
%   step      - training step (0 to 100,000)
%   epoch     - number of passes through the dataset
%   loss      - total loss = L1 loss + 10 x KL loss
%   l1_loss   - L1 loss: average difference between the predicted and the
%               recorded (demonstrated) joint positions. Lower = closer match.
%   kld_loss  - KL loss: regularization term of ACT's "style" variable
%   grad_norm - size of each weight update (lower = more stable training)
%
% Training setup: 111 episodes (68,937 frames), 100,000 steps, batch size 8,
% learning rate 1e-5, NVIDIA L4 GPU on Google Colab Pro (~9 h 42 min).
%
% Usage: put this file in the same folder as losses.csv and press Run.

clear; clc; close all;

%% 1. Load the data
T = readtable('losses.csv');

%% 2. Plot total loss and L1 loss
fig = figure('Color', 'w', 'Position', [100 100 760 430]);
if exist('theme', 'file'), theme(fig, 'light'); end  % white background even if MATLAB is in dark mode
semilogy(T.step, T.loss, '-', 'LineWidth', 1.6, 'Color', [0.12 0.31 0.47], 'DisplayName', 'Total loss'); hold on;
semilogy(T.step, T.l1_loss, '--', 'LineWidth', 1.6, 'Color', [0.85 0.51 0.17], 'DisplayName', 'L1 (action) loss');
grid on; box on;
xlabel('Training steps');
ylabel('Training loss');
yt = [0.05 0.1 0.2 0.5 1 2 5 10]; ytl = {'0.05','0.1','0.2','0.5','1','2','5','10'};  % plain numbers instead of 10^x
ylim([0.05 10]); yticks(yt); yticklabels(ytl);
legend('Location', 'northeast', 'Box', 'off');
xlim([0 100000]);
xticks(0:20000:100000);
xticklabels({'0', '20k', '40k', '60k', '80k', '100k'});
ax = gca; ax.Toolbar.Visible = 'off';
set(gca, 'FontName', 'Times New Roman', 'FontSize', 12);

% Label the first and last values
text(T.step(1) + 1500, T.loss(1), sprintf('%.3f', T.loss(1)), ...
    'FontName', 'Times New Roman', 'FontSize', 11);
text(T.step(end) - 9000, T.loss(end) * 1.25, sprintf('%.3f', T.loss(end)), ...
    'FontName', 'Times New Roman', 'FontSize', 11);

%% 3. Save the figure for the report
exportgraphics(fig, 'report_loss_graph_matlab.png', 'Resolution', 300);

%% 4. Build the summary of the results
checkpoints = [200 1000 10000 20000 50000 100000];
lines = {'ACT training loss summary', ''};
lines{end+1} = sprintf('%10s %12s %10s %10s', 'Step', 'Total loss', 'L1 loss', 'KL loss');
for s = checkpoints
    [~, i] = min(abs(T.step - s));
    lines{end+1} = sprintf('%10d %12.3f %10.3f %10.4f', T.step(i), T.loss(i), T.l1_loss(i), T.kld_loss(i));
end
lines{end+1} = '';
lines{end+1} = sprintf('Total loss reduced by %.1f%% (%.3f -> %.3f)', 100 * (1 - T.loss(end) / T.loss(1)), T.loss(1), T.loss(end));
lines{end+1} = sprintf('L1 loss reduced by %.1f%% (%.3f -> %.3f)', 100 * (1 - T.l1_loss(end) / T.l1_loss(1)), T.l1_loss(1), T.l1_loss(end));

% Print it in the Command Window
fprintf('\n%s\n', strjoin(lines, newline));

% Save it as a text file
writelines(string(lines), 'training_loss_summary.txt');

%% 5. Save one image with the plot and the summary together
fig2 = figure('Color', 'w', 'Position', [100 100 760 720]);
if exist('theme', 'file'), theme(fig2, 'light'); end
tl = tiledlayout(fig2, 5, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
ax2 = nexttile(tl, [3 1]);
copyobj(get(ax, 'Children'), ax2);
set(ax2, 'YScale', 'log', 'XLim', [0 100000], 'XTick', 0:20000:100000, ...
    'XTickLabel', {'0', '20k', '40k', '60k', '80k', '100k'}, ...
    'FontName', 'Times New Roman', 'FontSize', 12, 'Box', 'on');
ax2.Toolbar.Visible = 'off';
grid(ax2, 'on'); xlabel(ax2, 'Training steps'); ylabel(ax2, 'Training loss');
set(ax2, 'YLim', [0.05 10], 'YTick', yt, 'YTickLabel', ytl);
legend(ax2, flipud(findobj(ax2, 'Type', 'line')), 'Location', 'northeast', 'Box', 'off');
axText = nexttile(tl, [2 1]); axis(axText, 'off');
text(axText, 0.5, 0.5, lines, 'FontName', 'Courier New', 'FontSize', 10.5, ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'Interpreter', 'none');
exportgraphics(fig2, 'report_loss_graph_with_summary.png', 'Resolution', 300);

%% 6. Explanation of the results
% - The total loss dropped quickly during the first ~10,000 steps, then kept
%   decreasing slowly until the end of training (7.345 -> 0.077).
% - The L1 loss, which measures how closely the predicted arm movements
%   match the demonstrations, decreased from 0.65 to 0.077.
% - The KL loss dropped to almost zero within ~20,000 steps (normal for ACT),
%   so after that point the total loss and the L1 loss overlap on the plot.
% - The curves decrease smoothly with no sudden jumps, which shows that
%   training was stable and the model kept learning throughout the run.
% - A low training loss shows the model learned the demonstrations well, but
%   it does not guarantee success on the real robot; that is measured by the
%   robot trials in Section 3.
