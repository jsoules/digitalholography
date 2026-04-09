%This tests the idea that we can use alternating projection to find the
%phases so that FT(D(\phi) v)= D(\theta)w. 
%Here v=(v_1,\dots,v_N) and w=(w_1,\dots,w_N) are non-negative vectors
%D(\theta)=diag(e^{i\theta_1},\dots,e^{i\theta_N}).
%
%its specifies the number of iterates
%seed is the random seed to choose initial (random) phases
%
function [z,fz,err,cerr] = TFTmod(v,w,its,seed)
%We input two positive vectors v and w and the number of iterates.
if abs(norm(v)-norm(w))> 10^(-13)  
   disp('Vectors must have the same norm')
   exit
end
N=length(v);
z0=v;
%Initialize the random number generator
rng(seed);
rth=rand(N,1);
%Initial random phases for z0
z0=z0.*exp(1i*rth);
    for j=1:its
        %Record the previous iterate
        z00=z0;
        %Take the unitary Fourier transform
        fz0=fft(z0)/sqrt(N);
        %Project onto the torus defined by w
        fz1=PA(fz0,w);
        %Take the unitary inverse Fourier transform
        z1=ifft(sqrt(N)*fz1);
        %Project onto the torus defined by v
        z0=PA(z1,v);
        %Check convergence of z0
        cerr(j)=norm(z00-z0);
        %Find the best rotation
        fz0=fft(z0)/sqrt(N);
        psi=-angle(fz0'*fz1);
        z0=exp(1i*psi)*z0;
        %Record the relative error
        err(j)=norm(z0-z1)/norm(z0);
    end
z=z0;
fz=fz1;

end


function z1=PA(z0,v)
%The projection onto the torus D(\theta)v
z1=(z0./abs(z0)).*v;
z1(isnan(z1))=0;
end

