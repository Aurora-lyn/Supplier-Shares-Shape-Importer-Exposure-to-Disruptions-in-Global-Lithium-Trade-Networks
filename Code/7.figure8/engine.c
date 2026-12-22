/* Monthly scenario model. Matrices are bilateral monthly trade in current USD.
   All countries in a wave trigger together; trial clearing never spends stock. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API
#endif

static const double cut = 0.007;

/* Record the unbuffered 0.1% cascade for every seed and its monthly gross loss. */
API void benchmark(int n,const double *w,const double *m,const double *x,double *ref,int32_t *sizes) {
    uint8_t *active=malloc(n);
    for(int seed=0;seed<n;seed++) {
        memset(active,0,n); active[seed]=1;
        double *g=ref+(size_t)seed*n;
        for(int j=0;j<n;j++) g[j]=cut*w[(size_t)seed*n+j];
        int count=1,changed=1;
        while(changed) {
            changed=0;
            for(int j=0;j<n;j++) if(!active[j] && g[j]>=.001*(m[j]+x[j])) {
                active[j]=2; changed++; count++;
            }
            for(int j=0;j<n;j++) if(active[j]==2) {
                active[j]=1;
                const double *row=w+(size_t)j*n;
                for(int k=0;k<n;k++) g[k]+=cut*row[k];
            }
        }
        sizes[seed]=count;
    }
    free(active);
}

/* Reports five annual amounts averaged over the exporting seeds: unmet, gross,
   new supply, effective recycled supply, and total stock consumed. The last
   field is rerouted deliveries (already balanced by donor stock withdrawals). */
API int evaluate(int n, const double *w,const double *m,const double *x,
                 const double *ref,int ncases,const double *params,int normal_stock,double *out) {
    double *arena=calloc((size_t)n*8,sizeof(double));
    uint8_t *active=malloc(n);
    if(!arena || !active) { free(arena);free(active);return 1; }
    double *stock=arena,*gross=stock+n,*need=gross+n,*offer=need+n,*local=offer+n,
           *resid=local+n,*trigger=resid+n,*initial=trigger+n;
    int exporters=0;
    for(int j=0;j<n;j++) exporters+=(x[j]>0);
    if(!exporters) {free(arena); free(active);return 2;}
    for(int sc=0;sc<ncases;sc++) {
        const double *p=params+(size_t)sc*6;
        const double beta=p[0], s=p[1], b=p[2], t=p[3], r=p[4];
        const int months=(int)p[5];
        double totals[6]={0};
        for(int j=0;j<n;j++) trigger[j]=beta*(m[j]+x[j]);
        for(int seed=0;seed<n;seed++) {
            if(x[seed]<=0) continue;
            memset(active,0,n); active[seed]=1;
            const double *stress=ref+(size_t)seed*n;
            for(int j=0;j<n;j++) {
                initial[j]=stock[j]=b*(normal_stock?m[j]:stress[j]);
                gross[j]=cut*w[(size_t)seed*n+j];
            }
            for(int month=0;month<months;month++) {
                double total_need,total_offer,shipped,fraction_receive,fraction_give;
                double sum_gross,sum_sub,sum_recycled,sum_local;
                int changed;
                do {
                    total_need=total_offer=sum_gross=sum_sub=sum_recycled=sum_local=0;
                    for(int j=0;j<n;j++) {
                        const double loss=gross[j];
                        /* A healthy existing supplier can increase deliveries to j up
                           to s times its unaffected baseline flow, capped at s*loss. */
                        const double other=fmax(0.,m[j]-loss/cut);
                        const double added=s*fmin(loss,other);
                        const double recycled=r*(loss-added);
                        const double gap=(loss-added)-recycled;
                        local[j]=fmin(stock[j],gap);
                        need[j]=gap-local[j];
                        /* A donor releases received imports, backed one-for-one by
                           its remaining stock. Cannot send more than usual exports. */
                        offer[j]=fmin(fmin(stock[j]-local[j],fmax(0.,m[j]-loss)),x[j]);
                        total_need+=need[j];total_offer+=offer[j];
                        sum_gross+=loss;sum_sub+=added;sum_recycled+=recycled;sum_local+=local[j];
                    }
                    shipped=fmin(t*total_need,total_offer);
                    fraction_receive=total_need>0?shipped/total_need:0;
                    fraction_give=total_offer>0?shipped/total_offer:0;
                    changed=0;
                    for(int j=0;j<n;j++) {
                        resid[j]=need[j]*(1-fraction_receive);
                        if(!active[j] && resid[j]>=trigger[j]) {active[j]=2;changed=1;}
                    }
                    if(changed) for(int i=0;i<n;i++) if(active[i]==2) {
                        active[i]=1;
                        const double *row=w+(size_t)i*n;
                        for(int j=0;j<n;j++) gross[j]+=cut*row[j];
                    }
                } while(changed);
                /* The finite stock is debited once, after all waves settle. */
                const double used=sum_local+shipped;
                int repeat=used==0?months-month:1;
                totals[0]+=(total_need-shipped)*repeat; totals[1]+=sum_gross*repeat;
                totals[2]+=sum_sub*repeat; totals[3]+=sum_recycled*repeat;
                totals[4]+=used*repeat; totals[5]+=shipped*repeat;
                if(used==0) break;
                for(int j=0;j<n;j++) {
                    stock[j]=fmax(0.,stock[j]-local[j]-offer[j]*fraction_give);
                    if(stock[j]>initial[j]+1e-7) {free(arena);free(active);return 3;}
                }
            }
        }
        for(int i=0;i<6;i++) out[(size_t)sc*6+i]=totals[i]/exporters;
    }
    free(arena);free(active);return 0;
}
