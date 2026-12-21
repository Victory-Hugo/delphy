#include "cadence.hpp"
#include "move.hpp"
#include "h20.hpp"
#include "lr_core.hpp"
#include "lr_testgen.hpp"
#include "support.inc"
#include "operator.inc"
#include "checkpoint15.inc"
#include "restore15.inc"
#include "probe15.inc"
#include "selection15.inc"
#include "exercise15.inc"
#include "tests.inc"
#include "online16.inc"
#include "trace17.inc"
#include "capture19.inc"
#include "move20.inc"
#include "capture21.inc"
#include "move22.inc"
#include "lr.inc"
#include "describe.inc"
#include "lrsmall.inc"
#include "lrequiv.inc"
#include "ess.inc"
#include "run16.inc"
};
auto b11_boundary(Run& r) -> void {
  auto* c=online::ctrl;
  if (c && c->enabled) {Kernel_test_peer::probe17(r,*c);c->result=Kernel_test_peer::exchange(r,*c);}
}
auto b11_gate(const Run&,double ratio,bool natural) -> bool {
  auto* c=online::ctrl;
  if (!c || !c->enabled) {return natural;}
  ++c->batches;c->correction=ratio;c->natural_batch=natural;
  c->last_batch=c->force_batch<0?natural:bool(c->force_batch);
  return c->last_batch;
}
}  // namespace delphy
int main(int argc,char** argv) try {
  using namespace delphy;
  auto start=online::Timer::now();
  auto scope=Local_arena_scope{};
  if (argc > 1 && std::string{argv[1]} == "--b18") {
    require(argc==17 && std::string{argv[11]}=="-" &&
            (std::string{argv[2]}=="live" || std::string{argv[2]}=="audit18") &&
            std::getenv("DELPHY_B17_TRACE")==nullptr &&
            std::getenv("DELPHY_B15_CAPTURE")==nullptr,"B18 fresh runs only");
    return Kernel_test_peer::run16(16,argv,argv[16]);
  }
  if (argc > 1 && std::string{argv[1]} == "--ess") { return Kernel_test_peer::ess(argc,argv); }
  if (argc > 1 && std::string{argv[1]} == "--lrsmall") { return Kernel_test_peer::lrsmall(argc,argv); }
  if (argc > 1 && std::string{argv[1]} == "--lrequiv") { return Kernel_test_peer::lrequiv(argc,argv); }
  if (argc > 3 && std::string{argv[1]} == "--describe") {
    // --describe SNAPSHOT CLI-ARGS...: settings of the research driver's Run and of the CLI's Run.
    auto s=Snapshot(argv[2]);
    auto pool=ctpl::thread_pool{1};
    auto live=Kernel_test_peer::init(pool,s,1);
    live->set_local_move_mix(Kernel_test_peer::parse_ess("b11=0").mix);
    std::cout<<"== driver\n";
    Kernel_test_peer::describe(*live,std::cout);
    auto args=std::vector<char*>{argv[0]};
    for (int i=3;i<argc;++i) { args.push_back(argv[i]); }
    auto cli=process_args(static_cast<int>(args.size()),args.data());
    std::cout<<"== cli\n";
    Kernel_test_peer::describe(*cli.run,std::cout);
    return 0;
  }
  if (argc > 1 && std::string{argv[1]} == "--b16") { return Kernel_test_peer::run16(argc,argv); }
  require(argc==11,"mode input seed move_seed pair cycles sha x target prefix");
  auto mode=std::string(argv[1]);
  auto s=Snapshot(argv[2]);
  auto seed=std::stoul(argv[3]);
  auto move_seed=std::stoull(argv[4]);
  int pair=std::stoi(argv[5]),cycles=std::stoi(argv[6]);
  auto pool=ctpl::thread_pool{1};
  auto live=Kernel_test_peer::init(pool,s,seed);
  if (mode == "--b15-restore") { Kernel_test_peer::restore15(*live, argv[8]); return 0; }
  auto panel=online::Panel(std::as_const(*live).tree(),live->calibrations(),{1841399,2539443,2572713,1865006});
  auto ctl=online::Control(panel,move_seed);
  if (mode == "--b15-test") {
    Kernel_test_peer::restore15(*live, argv[8]);
    return Kernel_test_peer::exercise15(*live,panel,pair,cycles,argv[10],move_seed,argv[9]);
  }
  auto prefix=std::string{argv[10]};
  auto events=std::ofstream(prefix+".events");
  events.exceptions(std::ios::badbit|std::ios::failbit);
  events<<std::setprecision(19)<<online::event_header;
  if (mode=="fixed") {
    int x=panel.node.at(std::stoi(argv[8])),b=panel.node.at(std::stoi(argv[9]));
    ctl.audit=true;
    Kernel_test_peer::audit(*live);
    auto initial=online::physical(std::as_const(*live).tree());
    for (int i=0;i<cycles;++i) {
      auto d=Kernel_test_peer::exchange(*live,ctl,x,b,true);
      d.write(events,pair,i);
    }
    require(initial==online::physical(std::as_const(*live).tree()),"replicates mutated source");
    return 0;
  }
  return Kernel_test_peer::run(*live,ctl,mode,start,cycles,pair,argv[7],prefix,events,s,argv[8]);
} catch (const std::exception& e) {
  std::cerr<<"B11 failure: "<<e.what()<<'\n';
  return 1;
}
