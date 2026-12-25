// Controls of the scripted client in llm_session_host.cc.
#ifndef LLM_SESSION_HOST_H_
#define LLM_SESSION_HOST_H_

#include <string>

void host_log(const std::string &line);
// `fault` happens in the program run after `runs` others.
void host_script(const char *fault, int runs);
// What the fault "interrupt" calls, as a signal handler would.
void host_interrupt(void (*call)());

#endif // LLM_SESSION_HOST_H_
