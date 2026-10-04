# Web UI test cases

## TC-LOGIN-001 Valid login
Priority: smoke. Steps: open the login page, enter standard_user and the password, press Login.
Expected: the inventory page opens and the title is Products. Covers REQ-LOGIN-001.

## TC-LOGIN-004 Locked out user
Priority: regression. Steps: log in as locked_out_user.
Expected: the locked out error message is shown and the URL stays on the login page.
Covers REQ-LOGIN-003.

## TC-LOGIN-005 Empty username
Priority: regression. Steps: leave the username empty, enter a password, press Login.
Expected: the message Username is required is shown. Covers REQ-LOGIN-004.

## TC-CART-001 Add backpack
Priority: smoke. Steps: log in, add Sauce Labs Backpack.
Expected: the cart badge shows 1. Covers REQ-CART-001.

## TC-CHK-001 Missing first name
Priority: regression. Steps: log in, add an item, open the cart, press Checkout, leave the
first name empty and continue. Expected: the First Name is required error. Covers REQ-CHK-001.