  static auto verify_bound(Run& r) -> void {
    auto main=r.bitgen_,part=r.subbitgens_[0];
    bind(r);
    r.bitgen_=main;r.subbitgens_[0]=part;
    audit(r);
  }
  static auto faults(Run& r,online::Control& c,const Snapshot& s,const std::string& patch) -> void {
    using namespace online;
    auto f=std::ifstream(patch);
    auto z=b10::read_patch(f,static_cast<int>(std::ssize(s.tree)),L,V);
    c.enabled=c.audit=true;
    r.next_global_move_step_=r.step_+r.local_moves_per_global_move_;
    c.force_batch=1;
    r.set_local_move_mix({.branch_reform=1.e12,.spr1_wide_fraction=.001});
    r.do_mcmc_steps(16);
    r.set_local_move_mix({.spr1_wide_fraction=.001});
    require(c.calls==0 && c.batches==1,"partial trigger");
    auto old=s.tree;
    rereference_to_root_sequence(old);
    auto check=old;
    for (const auto& [i,n]:z.nodes) {check.at(i)=r.tree_.at(i);}
    bool unsafe=!same_tree(check,old);
    if (c.panel.id.at(z.x)==705) {
      bool caught=false;
      try {
        require(!unsafe,"stale frozen patch");
        auto tmp=s.tree;apply(tmp,z);
      } catch (const std::runtime_error& e) {
        if (std::string(e.what())!="stale frozen patch") {throw;}
        caught=true;
      }
      require(caught,"p081 stale patch not detected");
    }
    verify_bound(r);
    auto state=r.tree_;
    auto cached=r.ref_cum_Q_l_;
    auto original=streams(r);
    auto before=model(r);
    auto posterior=r.log_posterior();
    auto version=r.ref_version_;
    for (int fault:{0,1,2}) {
      c.fail=fault;c.force_update=fault==0?0:1;
      auto random=c.select;
      bool caught=false;
      try {
        auto d=exchange(r,c,z.x,z.b);
        require(d.status=="reject" && d.verified && !fault,"unexpected commit");
      } catch (const std::runtime_error& e) {
        if (!fault || std::string(e.what())!=(fault==1?"injected build":"injected verification")) {throw;}
        caught=true;
      }
      require(caught==bool(fault) && same_tree(state,r.tree_) && cached==r.ref_cum_Q_l_ &&
              version==r.ref_version_ && streams(r)==original && random!=c.select && model(r)==before &&
              r.log_posterior()==posterior,"transaction state");
      audit(r);
    }
    c.fail=0;c.force_update=1;
    auto d=exchange(r,c,z.x,z.b);
    require(d.status=="accept" && d.verified && !same_tree(state,r.tree_) && streams(r)==original,"live write");
    auto after=r.tree_;
    auto sub=r.subbitgens_[0];
    c.force_batch=0;
    r.do_mcmc_steps(128);
    require(c.batches==2 && !c.last_batch && same_tree(r.tree_,after) && sub!=r.subbitgens_[0],"post rollback");
    verify_bound(r);
    auto pre=r.step_;
    c.force_batch=-1;c.force_update=-1;
    r.next_global_move_step_=pre+64;
    r.do_mcmc_steps(21);
    require(c.calls==4,"trigger on partial");
    r.do_mcmc_steps(43);
    require(c.calls==5,"trigger at exact boundary");
    auto old_model=model(r);
    auto mu=r.mu(),tau=r.skygrid_tau_;
    auto old_sky=sky(r).gamma();
    r.do_mcmc_steps(41700);
    require(old_model!=model(r) && mu!=r.mu() && old_sky!=sky(r).gamma() && tau!=r.skygrid_tau_,"global updates");
    auto current=model(r);
    verify_bound(r);
    int src=-1,dst=-1;
    for (int i:c.panel.eligible) {
      auto a=c.panel.sibling(r.tree_,i);
      if (r.tree_.at(i).parent!=r.tree_.root && c.panel.tips.contains(a)) {
        src=i;
        for (int v:c.panel.eligible) {if (v!=i && v!=a) {dst=v;break;}}
        break;
      }
    }
    require(src>=0 && dst>=0,"eligible dynamic test");
    c.force_update=1;
    auto fresh=exchange(r,c,src,dst);
    require(current==model(r) && fresh.verified,"model reverted");
    std::cout<<"PASS stale="<<unsafe<<" build=1 check=1 reject=1 accepted_then_rollback=1 split=1 global=1"
             <<" online="<<d.verified<<" after_global="<<fresh.verified<<" model="<<current<<std::endl;
  }
  static auto run(Run& r,online::Control& c,const std::string& mode,online::Timer::time_point start,
                  int cycles,int pair,const std::string& source,const std::string& prefix,
                  std::ostream& events,const Snapshot& s,const std::string& patch) -> int {
    using namespace online;
    ctrl=&c;
    if (mode=="fault") {faults(r,c,s,patch);return 0;}
    c.enabled=mode=="on" || mode=="audit" || mode=="lazytest";
    c.lazy=mode=="on" || mode=="lazytest";
    c.audit=mode=="audit" || mode=="lazytest";
    require(c.enabled || mode=="off" || mode=="offcheck","unknown mode");
    bool detailed=c.audit || mode=="offcheck";
    require(r.step_==0 && r.next_global_move_step_<=0 && r.local_moves_per_global_move_==41700,"initial schedule");
    auto init_sha=digest(physical(s.tree)+physical(r.tree_)+model(r)+source);
    auto f=std::ofstream(prefix+".traces");
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f<<std::setprecision(17)<<"arm\tpair\tcycle\telapsed_s\tnumMuts\trootHeight\tclockRate\tposterior\tpos63"
      "\tsource_sha\tseed\tinit_sha\tstep\tbefore_pos\tbatch_accept\tlocal_switch\toperator_switch\tmu_per_day\ttau"
      "\tref_version\tmodel_sha\ttree_sha\trng_sha\n";
    std::unique_ptr<online::Boundary14> b14;
    if (mode=="on") {b14=std::make_unique<online::Boundary14>(prefix,c.panel,r.calibrations_);}
    auto previous=c.panel.position(r.tree_);
    for (int j=0;j<=cycles;++j) {
      auto accepted=r.exact_batches_accepted_;
      if (j) {
        r.do_mcmc_steps(41700);
        require(r.step_==41700LL*j && r.exact_batches_proposed_==j && c.calls==(c.enabled?j:0),"period trigger");
      }
      auto pos=c.panel.position(r.tree_);
      auto pre=j && c.enabled ? c.result.prior_pos : pos;
      auto n=r.num_muts();
      if (b14 && online::Boundary14::due(pair,j)) {
        require(r.exact_coalescent_correction_ && r.num_parts_==1,"B14 exact single-thread mode");
        b14->record(r.tree_,r.evo_,sky(r),pair,j,n);
        if (std::getenv("DELPHY_B15_CAPTURE") != nullptr) {
          capture15(r, prefix + ".cycle" + std::to_string(j) + ".state");
        }
      }
      auto logp=r.log_posterior();
      require(std::isfinite(logp) && n>=0,"posterior");
      if (j && c.enabled) {
        require(c.result.after==n && c.result.final_pos==pos,"terminal ledger");
        c.result.write(events,pair,j);
      }
      f<<(c.enabled?"on":"off")<<'\t'<<pair<<'\t'<<j<<'\t'<<(j?elapsed(start):0.)<<'\t'<<n<<'\t'
       <<-r.tree_.at_root().t/365.<<'\t'<<365.*r.mu()<<'\t'<<logp<<'\t'<<pos<<'\t'<<source<<'\t'
       <<r.prng_seed_<<'\t'<<init_sha<<'\t'<<r.step_<<'\t'<<pre<<'\t'<<r.exact_batches_accepted_-accepted
       <<'\t'<<(pre!=previous)<<'\t'<<(pre!=pos)<<'\t'<<r.mu()<<'\t'<<r.skygrid_tau_<<'\t'<<r.ref_version_
       <<'\t'<<model(r)<<'\t'<<(detailed?physical(r.tree_):"NA")<<'\t'<<(detailed?streams(r):"NA")<<std::endl;
      previous=pos;
    }
    std::cout<<std::setprecision(17)<<"PASS cycles="<<cycles<<" calls="<<c.calls<<" batch_accepted="
             <<r.exact_batches_accepted_<<" eligible="<<c.panel.eligible.size()<<" elapsed="<<elapsed(start)<<std::endl;
    return 0;
  }
