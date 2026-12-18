#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace b18 {
// The map from labels to physical tips is stable in B11. Current tree, ages,
// masks, sibling and accept/reject history of this run never enter the table.
class Frozen {
    std::vector<int> all_, sub_;
    static void check(bool value, const char* why) {
        if (!value) throw std::invalid_argument(why);
    }
public:
    Frozen() = default;
    template<class Panel>
    Frozen(const Panel& panel, std::istream& in) {
        std::string magic;
        int n=0,m=0;
        check(bool(in>>magic>>n>>m) && magic=="B18p1" && n>0 && n==static_cast<int>(panel.eligible.size()) &&
              m>0 && m<=n,"B18 bad table or sizes");
        std::set<int> seen;
        for (auto node:panel.eligible) {
            int id=-1;
            check(bool(in>>id) && id>=0 && seen.insert(id).second &&
                  panel.id.at(node)==id && panel.node.at(id)==node,"B18 eligibility labels mismatch");
            all_.push_back(node);
        }
        int last=-1;
        for (int i=0;i<m;++i) {
            int id=-1;
            check(bool(in>>id) && id>last && seen.count(id),"B18 invalid priority label");
            sub_.push_back(panel.node.at(id));
            last=id;
        }
        in>>std::ws;
        check(in.eof() && !in.bad(),"B18 extra input");
    }
    bool active() const {return !sub_.empty();}
    template<class RNG>
    int draw(RNG& rng) const {
        check(active(),"B18 missing table");
        const auto& pool=std::uniform_int_distribution<int>(0,1)(rng)?sub_:all_;
        const int k=std::uniform_int_distribution<int>(0,static_cast<int>(pool.size())-1)(rng);
        return pool.at(k);
    }
    double probability(int node) const {
        check(active(),"B18 missing table");
        if (std::find(all_.begin(),all_.end(),node)==all_.end())return 0.;
        return .5/all_.size() + (std::find(sub_.begin(),sub_.end(),node)==sub_.end()?0.:.5/sub_.size());
    }
};
}
