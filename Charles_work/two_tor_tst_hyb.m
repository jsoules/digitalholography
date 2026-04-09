%This program tests the hybrid algorithm in TFThybrid
%for finding an intersection of two tori in C^N
%
%clear all
%
N=100;
M=300;
b=1;
clear resid_i err v0 w0 v w zz uu zm fzm um residm cerrm
%This seed defines the example specified by v0
seed0=32;
rng(seed0);
v0=(rand(N,1)+1i*rand(N,1));
%Finds its Fourier transform
w0=fft(v0)/sqrt(N);
%Compute the pointwise absolute values to define the two tori.
v=abs(v0);
w=abs(w0);
%
for j=1:M
    seed_i(j)=j+11;
[z,fz,u,resid,cerr]=TFThybrid(v,w,10000,j+11);

psi=-angle(v0'*u);
        zz=exp(1i*psi)*u;
        err(j)=norm(zz-v0)/norm(v0);
%What was the the minimum error from the jth attempt
resid_i(j)=max(resid(1),resid(2));
end
%Sort the resids in ascending order and the corresponding seeds
[s_resid,s_i]=sort(resid_i);
figure
kk=0;
for k=1:20
%Run the algorithm on the minimum error choice of initial phases
    [zm,fzm,um,residm,cerrm]=TFThybrid(v,w,100000,seed_i(s_i(k)));
    if max(residm) <10^(-9)
        %print out the good seeds
        s_i(k);
        %Keep the convergent results
        kk=kk+1;
        zz(:,kk)=zm(:);
        uu(:,kk)=um(:);
        semilogy(cerrm)
        hold on
        title('Distances between successive iterates')
    end
end
%Compare to the original
uu(:,kk+1)=v0;
for l=1:kk
    for m=(l+1):(kk+1)
        dd(l,m)=cdist(uu(:,l),uu(:,m));
    end
end
figure
surf(dd)
view(0,90)
title('Pairwise distances between fixed points')
%
    psi=-angle(v0'*um);
    zz=exp(1i*psi)*um;
    errm=norm(zz-v0)/norm(v0);
    title(sprintf('resid = %d, err = %d',residm(1)+residm(2),errm))