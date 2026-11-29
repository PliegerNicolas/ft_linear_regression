# Usage: include mk/messages.mk

#* *************************************************************************** *#
#* *                               REQUIREMENTS                              * *#
#* *************************************************************************** *#

messages.required_variables := RESET BOLD GREEN YELLOW CYAN ORANGE

$(foreach variable,$(messages.required_variables),$(if $(strip $($(variable))),,$(error $(variable) is undefined or empty)))

#* *************************************************************************** *#
#* *                                 HELPERS                                 * *#
#* *************************************************************************** *#

define messages.print
    printf '%s\n' "$(1)"
endef

#* *************************************************************************** *#
#* *                                 MESSAGES                                * *#
#* *************************************************************************** *#

define messages.venv.create
    $(call messages.print,🐍 $(YELLOW)Creating virtual environment $(BOLD)$(CYAN)$(1)$(RESET)$(YELLOW)...$(RESET))
endef

define messages.venv.setup
    $(call messages.print,📦 $(YELLOW)Installing $(BOLD)$(CYAN)$(1)$(RESET)$(YELLOW) into $(BOLD)$(CYAN)$(2)$(RESET)$(YELLOW)...$(RESET))
endef

define messages.venv.success
    $(call messages.print,✅ $(GREEN)$(BOLD)$(1)$(RESET)$(GREEN) is ready$(RESET))
endef

define messages.clean
    $(call messages.print,🧹 $(ORANGE)Removing generated files in $(BOLD)$(1)$(RESET)$(ORANGE)...$(RESET))
endef

define messages.fclean
    $(call messages.print,🗑️  $(ORANGE)Removing virtual environment $(BOLD)$(1)$(RESET)$(ORANGE)...$(RESET))
endef
