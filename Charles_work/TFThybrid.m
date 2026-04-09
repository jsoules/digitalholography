%This tests the idea that we can use a hybriud map to find the
%phases so that FT(D(\phi) v)= D(\theta)w. 
%Here v=(v_1,\dots,v_N) and w=(w_1,\dots,w_N) are non-negative vectors
%D(\theta)=diag(e^{i\theta_1},\dots,e^{i\theta_N}).
%
%its specifies the number of iterates
%seed is the random seed to choose initial (random) phases
%
function [z,fz,u,resid,cerr] = TFThybrid(v,w,its,seed,b)
%We input two positive vectors v and w and the number of iterates.
if abs(norm(v)-norm(w))> 10^(-13)  
   disp('Vectors must have the same norm')
   exit
end
N=length(v);
z0=v;
%Use the relaxation parameter if its given, otherwise set to 1
if nargin <5
    b=1;
end
%Initialize the random number generator
rng(seed);
rth=rand(N,1);
%Initial random phases for z0
z0=z0.*exp(2*pi*1i*rth);
%Here we iterate the hybrid map
    for j=1:its
        %Record the previous iterat
        z00=z0;
        [z0,fz1,u0]=HyMap(z0,v,w,b);
        %Check convergence of z0
        cerr(j)=norm(z00-z0);
    end
    %Record the final relative residuals
    resid(1)=norm(abs(u0)-v)/norm(v);
    resid(2)=norm(abs(fft(u0/sqrt(N)))-w)/norm(w);
z=z0;
fz=fz1;
u=u0;
end


function z1=PA(z0,v)
%The projection onto the torus D(\theta)v
z1=(z0./abs(z0)).*v;
z1(isnan(z1))=0;
end

function d = cdist(x,y)
%Compute the distance between two vectors mod the diagonal action of C^*.
%
%Make sure the vectors have the same length
x=x/norm(x);
y=y/norm(y);
%Find the rotation that minimizes the distance
ang=-angle(x'*y);
d=norm(x-exp(1i*ang)*y)
end

function [zout,fzout,uout]=HyMap(z0,v,w,b);
%This is the hybrid map defined by 2 tori
%abs(z)=v and abs(z)=w
%
%Take the unitary Fourier transform
    N=length(z0);
    fz0=fft(z0)/sqrt(N);
    %Project onto the torus defined by w
    fz1=PA(fz0,w);
    %This is F(R_B(z0));
    frz1=(1+b)*fz1-fz0;
    %Take the unitary inverse Fourier transforms
    rz1=ifft(sqrt(N)*frz1);
    z1=ifft(sqrt(N)*fz1);
    %Project onto the torus defined by v
    z2=PA(rz1,v);
    %The hybrid map
    zout=z0+z2-b*z1;
    %Project z0 onto the torus defined by v
    u0=fft(z0/sqrt(N));
    u0=PA(u0,w);
    uout=ifft(u0*sqrt(N));
    fzout=fz1;
end

