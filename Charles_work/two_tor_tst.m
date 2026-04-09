%This program tests the alternating projection algorithm in TFTmod
%for finding an intersection of two tori in C^N
%Choose a random complex vector of length
N=100;
v0=(rand(N,1)+1i*rand(N,1));
%Finds its Fourier transform
w0=fft(v0)/sqrt(N);
%Compute the pointwise absolute values to define the two tori.
v=abs(v0);
w=abs(w0);
for j=1:5000
[z,fz,err,cerr]=TFTmod(v,w,2000,j+10);
%What was the the minimum error from the jth attempt
min_err(j)=min(err);
end
%Find the iterates with the smallest error
[minerr, ii]=min(min_err)
%Run the algorithm on the minimum error choice of initial phases
[zm,fzm,errm,cerrm]=TFTmod(v,w,20000,ii+10);
%Plot the errors and rate of convergence
figure
subplot(1,2,1)
semilogy(errm)
title('Error: Dist. between 2 guesses')
subplot(1,2,2)
semilogy(cerrm)
title('Dist. between successive iterates')
