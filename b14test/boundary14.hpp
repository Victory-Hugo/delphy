#pragma once
// Read-only boundary export for the isolated diagnostic test binary.
// All times are ages in days. All site labels on disk start at one.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace delphy::online {
struct Boundary14 {
    const Panel& panel;
    std::string prefix;
    std::set<int> g,no;
    Boundary14(const std::string& path,const Panel& source,const Calibration_set& cal)
            : panel(source),prefix(path) {
        require(panel.node.size()==1043 && cal.size()==2,"B14 sample and calibration counts");
        require(panel.sizes==Tail{1841399,2539443,2572713,1865006},"B14 augmented base counts");
        std::ifstream in("b6_ids.txt");
        require(in.is_open(),"B14 missing b6_ids.txt");
        for (std::string line;std::getline(in,line);) {
            int id; std::string extra;
            std::istringstream rec(line);
            require((rec>>id) && !(rec>>extra) && panel.node.contains(id) &&
                    g.insert(id).second,"B14 invalid leaf in B6");
        }
        require(in.eof() && g.size()==386 && g.erase(364)==1 && g.erase(750)==1 &&
                !g.contains(63) && !g.contains(173) && panel.node.contains(63) &&
                panel.node.contains(173),"B14 unexpected B6");
        bool have_g=false;
        for (const auto& group:cal.calibrations) {
            require(group.require_monophyly && !group.all_tips,"B14 unexpected calibration");
            std::set<int> leaves;
            for (const auto& name:group.taxa) {
                int id=number_id(name);
                require(g.contains(id) && leaves.insert(id).second,"B14 calibration outside G or duplicate");
            }
            if (leaves==g) {have_g=true;}
            else {no=leaves;}
        }
        require(have_g && no.size()==329,"B14 expected nested G and NO calibrations");
    }
    static bool due(int pair,int j) {
        static const std::set<int> shared{0,25,2025,2250,2500};
        static const std::set<int> chain3{1915,1966,1967,2080,2081,2082,2119,2120,2121,
                                         2023,2084,2118,2270,2281,2297,2306};
        return ((pair==1 || pair==3) && shared.contains(j)) || (pair==3 && chain3.contains(j));
    }
    struct Counts {int all=0,ng=0,nx=0,nz=0,nno=0;};
    static void array(std::ostream& out,const auto& values) {
        bool first=true;
        out<<'[';
        for (auto x:values) {
            require(std::isfinite(static_cast<double>(x)),"B14 nonfinite model number");
            if (!first) {out<<',';}
            first=false; out<<x;
        }
        out<<']';
    }
    static std::ofstream open(const std::filesystem::path& file) {
        std::ofstream out;
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.imbue(std::locale::classic());
        out.open(file);
        out<<std::setprecision(17);
        return out;
    }
    void record(const Phylo_tree& t,const Global_evo_model& evo,const Skygrid_pop_model& sky,
                int pair,int cycle,long long M) const {
        if (!due(pair,cycle)) {return;}
        require(evo.num_partitions()==1 && sky.type()==Skygrid_pop_model::Type::k_staircase &&
                std::ranges::all_of(evo.nu_l,[](double v){return v==1.;}),"B14 expected single uniform partition and Skygrid");
        const auto& knots=sky.x();
        require(knots.size()==sky.gamma().size() && !knots.empty() && knots.back()<=0. &&
                std::adjacent_find(knots.begin(),knots.end(),[](double a,double b){return a>=b;})==knots.end(),
                "B14 invalid Skygrid");
        int G=-1,X=-1,Z=-1,U=-1,NO=-1;
        std::set<int> seen;
        long long checked=0;
        auto visit=[&](auto&& self,int i)->Counts {
            require(seen.insert(i).second,"B14 tree cycle");
            const auto& n=t.at(i);
            require(std::isfinite(n.t) && n.t<=0,"B14 invalid node time");
            if (i!=t.root) {
                require(t.at(n.parent).t<n.t,"B14 nonpositive branch");
                checked+=std::ssize(n.mutations);
            }
            if (n.is_tip()) {
                int id=number_id(n.name);
                require(n.t==0 && panel.node.at(id)==i,"B14 changed tip label or date");
                return {1,int(g.contains(id)),int(id==364 || id==750),int(id==63 || id==173),int(no.contains(id))};
            }
            int l=n.left_child(),r=n.right_child();
            require(t.at(l).parent==i && t.at(r).parent==i,"B14 parent mismatch");
            auto a=self(self,l),b=self(self,r);
            Counts c{a.all+b.all,a.ng+b.ng,a.nx+b.nx,a.nz+b.nz,a.nno+b.nno};
            if (c.all==384 && c.ng==384) {G=i;}
            if (c.all==329 && c.nno==329) {NO=i;}
            if (c.all==2 && c.nx==2) {X=i;}
            if (c.all==2 && c.nz==2) {Z=i;}
            if (c.all==388 && c.ng==384 && c.nx==2 && c.nz==2) {U=i;}
            return c;
        };
        const auto root_count=visit(visit,t.root);
        require(root_count.all==1043 && seen.size()==2085 && std::ssize(t)==2085 &&
                checked==M && G>=0 && NO>=0,"B14 tree count, calibration or M mismatch");
        // Exercise the real column codec even for the two ineligible smoke states.
        Columns w(t,panel.sizes);
        int represented=w.size();
        for (int k=0;k<4;++k) {represented+=w.ordinary(k);}
        require(represented==L && std::ssize(w.seq(G))==w.size(),"B14 column count");
        const auto dir=std::filesystem::path(prefix+".b14_"+std::to_string(cycle));
        require(std::filesystem::create_directory(dir),"B14 output directory already exists");
        auto meta=open(dir/"meta.json");
        meta<<"{\"pair\":"<<pair<<",\"cycle\":"<<cycle;
        if (X<0 || Z<0 || U<0 || U==t.root) {
            const char* why=X<0?"X_not_clade":Z<0?"Z_not_clade":U<0?"U_not_clade":"U_is_root";
            meta<<",\"resolution\":\"other\",\"reason\":\""<<why<<"\"}\n";
            meta.close();
            return;
        }
        const int P=t.at(U).parent;
        int J=-1;
        std::string resolution;
        for (auto [key,i]:std::array<std::pair<char,int>,3>{{{'G',G},{'X',X},{'Z',Z}}}) {
            if (t.at(i).parent!=U) {
                if (J<0) {J=t.at(i).parent;}
                require(t.at(i).parent==J && t.at(J).parent==U,"B14 unresolved internal group");
                resolution.push_back(key);
            }
        }
        require(resolution.size()==2,"B14 expected exactly one binary resolution");
        constexpr char names[]="PUJGXZ";
        const std::array<int,6> ids{P,U,J,G,X,Z};
        std::array<const Row*,6> rows{};
        meta<<",\"resolution\":\""<<resolution<<"\",\"ages\":{";
        for (int k=0;k<6;++k) {
            rows[k]=&w.seq(ids[k]); // std::map nodes are stable under insertion.
            if (k) {meta<<',';}
            meta<<'"'<<names[k]<<"\":"<<-t.at(ids[k]).t;
        }
        meta<<"},\"q\":[";
        auto Q=generator(evo);
        for (int i=0;i<4;++i) {
            if (i) {meta<<',';}
            array(meta,Q[i]);
        }
        meta<<"],\"knots\":";array(meta,sky.x());
        meta<<",\"gamma\":";array(meta,sky.gamma());
        std::vector<double> events;
        for (auto i:seen) {if (i!=J && !t.at(i).is_tip()) {events.push_back(-t.at(i).t);}}
        require(events.size()==1041,"B14 skeleton count");
        std::ranges::sort(events);
        meta<<",\"events\":";array(meta,events);
        meta<<",\"M\":"<<M<<",\"tail\":";array(meta,panel.sizes);
        auto states=open(dir/"states.tsv");
        states<<"site\tP\tU\tJ\tG\tX\tZ\n";
        for (int j=0;j<w.size();++j) {
            states<<w.label(j)+1;
            for (auto ptr:rows) {
                int b=ptr->at(j);
                require(b<=4 && (j<V || b<4),"B14 invalid endpoint");
                states<<'\t'<<b;
            }
            states<<'\n';
            for (int k=1;k<=2;++k) {
                const auto& n=t.at(ids[k]);
                bool absent=w.seq(n.left_child())[j]==4 && w.seq(n.right_child())[j]==4;
                require((rows[k]->at(j)==4)==absent,"B14 noncanonical missation");
            }
        }
        states.close();
        auto paths=open(dir/"paths.tsv");
        paths<<"child\tsite\tfrom\tto\tage\n";
        for (int k=1;k<6;++k) {
            for (const auto& m:t.at(ids[k]).mutations) {
                paths<<names[k]<<'\t'<<m.site+1<<'\t'<<index_of(m.from)<<'\t'<<index_of(m.to)<<'\t'<<-m.t<<'\n';
            }
        }
        paths.close();
        meta<<"}\n";meta.close();
    }
};
}
