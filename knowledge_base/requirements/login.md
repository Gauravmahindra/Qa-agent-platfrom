# Login requirements

## REQ-LOGIN-001 Valid login
A registered user enters a username and password and presses Login.
On success the user lands on the inventory page at /inventory.html.

## REQ-LOGIN-002 Invalid credentials
If the username and password do not match any user, the page stays on login
and shows: "Epic sadface: Username and password do not match any user in this service".

## REQ-LOGIN-003 Locked out user
The user locked_out_user can never log in.
The page shows: "Epic sadface: Sorry, this user has been locked out."

## REQ-LOGIN-004 Mandatory fields
An empty username shows "Epic sadface: Username is required".
An empty password shows "Epic sadface: Password is required".
Username is validated before password.

## Test users
Accepted users: standard_user, locked_out_user, problem_user,
performance_glitch_user, error_user, visual_user. The shared password is secret_sauce.