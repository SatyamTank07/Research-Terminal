import { createAccount, logIn, setFirstPassword } from './authService'

export type FormName = 'log-in' | 'local-log-in' | 'first-password' | 'create-account'

/** What each form of the login page says and does. */
export const FORMS = {
  'log-in': { title: 'Log in', text: 'Access is by invitation.', button: 'LOG IN', setsPassword: false, send: logIn },
  'local-log-in': {
    title: 'Log in',
    text: 'Use the email and password you chose on this computer.',
    button: 'LOG IN',
    setsPassword: false,
    send: logIn,
  },
  'first-password': {
    title: 'Set your password',
    text: 'Use the email the admin added for you.',
    button: 'SET PASSWORD',
    setsPassword: true,
    send: setFirstPassword,
  },
  'create-account': {
    title: 'Create your account',
    text: 'It stays on this computer, with one exception: your email is sent to the SEC when filings are downloaded, as they require.',
    button: 'CREATE ACCOUNT',
    setsPassword: true,
    send: createAccount,
  },
} as const
