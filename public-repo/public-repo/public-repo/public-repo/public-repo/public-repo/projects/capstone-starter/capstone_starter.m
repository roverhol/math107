% capstone_starter.m -- Plan A vs Plan B on your clip.
%
% Before running: run capstone_preprocess.py (on a laptop or in Colab) so that
% frames.mat is in the same folder as this file.
%
% YOUR JOB: fill in the four places marked  TODO 1, 2, 3, 4.  Everything else is provided.
% Search for "TODO" to find them.  The program stops with a message until all four are done.
%
% Run:  capstone_starter      (from the folder that holds this file and frames.mat)
%
% It creates:
%   error_vs_k.png         the figure for your one-page document
%   singular_values.png    singular values of a frame vs a difference
%   planA_k8.gif, planB_k8.gif    playable reconstructions (k = GIF_K)

1;   % this line makes the file a script, so the functions below can be defined first

% ------------------------------------------------------------------ TODO 1
function Ak = rank_k(A, k)
  % Best rank-k approximation of the matrix A, built from its SVD.
  [U, S, V] = svd(A, 'econ');      % A = U*S*V'
  % TODO 1: keep only the first k columns of U, the top-left k-by-k block of S,
  %         and the first k columns of V, then multiply them back together.
  error('TODO 1: finish rank_k');
end

% ------------------------------------------------------------------ TODO 2
function e = rel_err(A, Ahat)
  % Relative Frobenius error  ||A - Ahat||_F / ||A||_F.
  % TODO 2: use norm(X, 'fro') for the numerator and the denominator.
  error('TODO 2: finish rel_err');
end

% ------------------------------------------------------------------ TODO 3
function s = storage_rank_k(k, m, n)
  % How many numbers a rank-k factorization stores (U_k, the k singular values, V_k).
  % TODO 3: U_k is m-by-k, V_k is n-by-k, and there are k singular values.
  error('TODO 3: finish storage_rank_k');
end

% ------------------------------------------------------------------ Plan A (provided)
function [R, secs] = plan_a(F, k)
  % Compress every frame on its own. R holds the rebuilt frames, secs is the time.
  T = size(F, 3);
  R = zeros(size(F));
  id = tic;
  for t = 1:T
    R(:,:,t) = rank_k(F(:,:,t), k);
  end
  secs = toc(id);
end

% ------------------------------------------------------------------ TODO 4
function [R, secs] = plan_b(F, k)
  % Compress frame 1, then each difference D_t = F_t - F_(t-1).
  T = size(F, 3);
  R = zeros(size(F));
  id = tic;
  R(:,:,1) = rank_k(F(:,:,1), k);          % rebuilt frame 1
  for t = 2:T
    D = F(:,:,t) - F(:,:,t-1);             % the true difference
    % TODO 4: rebuilt frame t = rebuilt frame (t-1) + rank-k version of D.
    %         Store it in R(:,:,t).  (R(:,:,t-1) is rebuilt frame t-1.)
    error('TODO 4: finish plan_b');
  end
  secs = toc(id);
end

% ==================================================================
% Everything below is provided.
% ==================================================================
function e = frame_errors(F, R)
  T = size(F, 3);
  e = zeros(1, T);
  for t = 1:T
    e(t) = rel_err(F(:,:,t), R(:,:,t));
  end
end

function save_gif(R, name, fps)
  T = size(R, 3);
  for t = 1:T
    G = uint8(255 * min(max(R(:,:,t), 0), 1));
    if t == 1
      imwrite(G, name, 'gif', 'DelayTime', 1/fps, 'LoopCount', Inf);
    else
      imwrite(G, name, 'gif', 'DelayTime', 1/fps, 'WriteMode', 'append');
    end
  end
end

KS = [1 2 4 8 16];   % ranks to try (the SAME k is used for every matrix in a plan)
GIF_K = 8;           % rank used for the playable GIFs (must be one of KS)
FPS = 15;

load('frames.mat');                % creates F, size m x n x T, values between 0 and 1
[m, n, T] = size(F);
printf('%d frames, each %d x %d\n', T, m, n);

nk = numel(KS);
Aerr = zeros(1, nk);   Berr = zeros(1, nk);   Bworst = zeros(1, nk);
Asec = zeros(1, nk);   Bsec = zeros(1, nk);

for i = 1:nk
  k = KS(i);
  [RA, Asec(i)] = plan_a(F, k);
  [RB, Bsec(i)] = plan_b(F, k);
  eA = frame_errors(F, RA);
  eB = frame_errors(F, RB);
  Aerr(i) = mean(eA);   Berr(i) = mean(eB);   Bworst(i) = max(eB);
  if k == GIF_K
    save_gif(RA, sprintf('planA_k%d.gif', k), FPS);
    save_gif(RB, sprintf('planB_k%d.gif', k), FPS);
  end
end

full_storage = T * m * n;
printf('\n  k   A mean err   B mean err   B worst err   storage (A = B)   full    A sec   B sec\n');
for i = 1:nk
  printf('%3d   %10.4f   %10.4f   %11.4f   %15d   %d   %6.3f  %6.3f\n', ...
         KS(i), Aerr(i), Berr(i), Bworst(i), T * storage_rank_k(KS(i), m, n), ...
         full_storage, Asec(i), Bsec(i));
end

% Figure 1: mean relative error vs k for both plans
figure(1); clf;
plot(KS, Aerr, 'o-', KS, Berr, 's-');
xlabel('rank k'); ylabel('mean relative error');
legend('Plan A (each frame)', 'Plan B (frame + differences)');
grid on;
print('-dpng', 'error_vs_k.png');

% Figure 2: singular values of a middle frame vs the difference leading into it
mid = floor(T/2) + 1;
s_frame = svd(F(:,:,mid));
s_diff  = svd(F(:,:,mid) - F(:,:,mid-1));
nsv = min(40, numel(s_frame));
figure(2); clf;
semilogy(1:nsv, s_frame(1:nsv), 'o-', 1:nsv, s_diff(1:nsv), 's-');
xlabel('index i'); ylabel('singular value sigma_i');
legend(sprintf('frame F_%d', mid), sprintf('difference D_%d', mid));
grid on;
print('-dpng', 'singular_values.png');

printf('\nSaved error_vs_k.png, singular_values.png, and the GIFs.\n');
